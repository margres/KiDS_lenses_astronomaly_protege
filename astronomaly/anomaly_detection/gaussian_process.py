import gc
import pickle
from os import path
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import WhiteKernel, Matern
from astronomaly.base.base_pipeline import PipelineStage
import logging
import os

def batch_predict(estimator, X, batch_size=5000):
    """
    Predict using GaussianProcessRegressor in batches to limit peak memory.

    sklearn GP predict() internally holds two (n_test × n_train) matrices
    simultaneously (K_trans and L⁻¹Kᵀ). Keeping batch_size small (5000)
    caps that peak regardless of dataset size.

    Parameters
    ----------
    estimator : GaussianProcessRegressor
    X : pd.DataFrame or np.ndarray
    batch_size : int
        Number of test points per prediction batch. Default 5000 limits peak
        kernel-matrix memory to ~(5000 × n_labels × 8 bytes) × 2.

    Returns
    -------
    scores : np.ndarray
        Mean predictions.
    stds : np.ndarray
        Standard deviation of predictions.
    """
    # Convert to float32 once — halves memory for every kernel computation.
    if hasattr(X, 'values'):
        X_arr = X.values.astype(np.float32)
    else:
        X_arr = np.asarray(X, dtype=np.float32)

    n_batches = (len(X_arr) + batch_size - 1) // batch_size
    scores = []
    stds = []
    for i in range(0, len(X_arr), batch_size):
        batch_num = i // batch_size + 1
        print(f"  GP predict batch {batch_num}/{n_batches}", end='\r')
        batch = X_arr[i:i + batch_size]
        s, std = estimator.predict(batch, return_std=True)
        scores.append(s)
        stds.append(std)
        del batch, s, std
        gc.collect()
    print()  # newline after the \r progress
    return np.concatenate(scores), np.concatenate(stds)



class GaussianProcess(PipelineStage):

    def __init__(self, features, ei_tradeoff=0.5, max_train_size=500, **kwargs):
        """
        Runs a Gaussian process regression algorithm to automatically find
        regions of interest without first running an anomaly detection
        algorithm.

        Parameters
        ----------
        features : pd.DataFrame
            The features on which the Gaussian process will be run. The human
            labels can only be provided at runtime, but the features are not
            expected to change.
        ei_tradeoff : float, optional
            The expected improvement trade off. Balances exploration against
            exploitation. Default is 0.5.
        max_train_size : int, optional
            Maximum number of labelled points used to fit the GP. If more
            labels exist, a random subsample of this size is drawn. Caps the
            O(n³) GP fitting cost and the O(n_train × n_test) prediction memory.
            Default 500.
        """
        super().__init__(features=features, ei_tradeoff=ei_tradeoff, **kwargs)

        self.estimator = None
        self.features = features
        self.ei_tradeoff = ei_tradeoff
        self.max_train_size = max_train_size

    def save_estimator(self):
        """
        Stores the estimator object to the output directory to allow quick 
        rerunning on new data.
        """
        if self.estimator is not None:
            f = open(path.join(self.output_dir, 'gp_estimator.pickle'), 'wb')
            pickle.dump(self.estimator, f)


    def save_ml_scores(self, scores_df, features_with_labels):

        n_labelled = (features_with_labels['human_label'] != -1).sum()

        outdir = path.join(self.output_dir, 'ml_scores')
        os.makedirs(outdir, exist_ok=True)

        fname = f"ml_scores_nlabelled_{n_labelled}.csv"
        fpath = path.join(outdir, fname)

        scores_df.to_csv(fpath)
        logging.getLogger().info(f"[INFO] Saved ML scores → {fpath}")


    def EI(self, mean, std, max_val):
        """
        Calculates the expected improvement to use as an acquisition function.
        Same as used in Walmsley et al. 2021. Code taken from 
        https://modal-python.readthedocs.io/en/latest/_modules/modAL/acquisition.html#max_EI

        Parameters
        ----------
        mean : np.array
            The predicted mean from the GP
        std : np.array
            The standard deviation from the GP
        max_val : float
            The current maximum user score seen so far
        """
        tradeoff = self.ei_tradeoff
        z = (mean - max_val - tradeoff) / std
        return (mean - max_val - tradeoff) * ndtr(z) + std * norm.pdf(z)

    def update(self, data):
        feature_cols = [col for col in data.columns.values if col not in
                        ['human_label', 
                         'score', 
                         'trained_score', 
                         'acquisition']]
        features = data[feature_cols]

        if 'human_label' in data.columns:
            labels = data['human_label']
        else:
            labels = [-1] * len(data)

        is_labelled = labels != -1
        y_labelled = labels[is_labelled]  
        X_labelled = features[is_labelled]

        # Allow the possibility of starting cold (no labels yet)
        if len(y_labelled) == 0:
            scores = [1] * len(data)
            acq = [1] * len(data)
        else:
            # Cap training set to avoid O(n³) blowup at high label counts.
            if len(y_labelled) > self.max_train_size:
                rng = np.random.default_rng(seed=42)
                idx = rng.choice(len(y_labelled), size=self.max_train_size,
                                 replace=False)
                X_fit = X_labelled.iloc[idx]
                y_fit = y_labelled.iloc[idx]
                print(f"  GP: subsampled {self.max_train_size}/{len(y_labelled)} "
                      f"labels for fitting")
            else:
                X_fit = X_labelled
                y_fit = y_labelled

            kernel = Matern() + WhiteKernel()
            self.estimator = GaussianProcessRegressor(kernel=kernel)
            print(f"  GP: fitting on {len(y_fit)} labels …")
            self.estimator.fit(X_fit, y_fit)
            del X_fit, y_fit
            gc.collect()

            print(f"  GP: predicting over {len(features)} objects …")
            scores, std = batch_predict(self.estimator, features)

            max_val = np.max(y_labelled)
            acq = self.EI(scores, std, max_val)
            del std
            gc.collect()

            if self.save_output:  # from PipelineStage superclass
                self.save_estimator()

        # duplicate score as trained_score so astronomaly understands it is 
        # also post-human
        return pd.DataFrame(
            index=features.index, 
            data=np.stack([scores, scores, acq], axis=1),  
            columns=['score', 'trained_score', 'acquisition']
        )

    def combine_data_frames(self, features, ml_df):
        """
        Convenience function to correctly combine dataframes.
        """
        return pd.concat((features, ml_df), axis=1, join='inner')

    def _execute_function(self, features_with_labels):
        """
        Does the work in actually running estimator.

        Parameters
        ----------
        data : pd.DataFrame or similar
            The anomalies dataframe that must include the column human_labels.

        Returns
        -------
        pd.DataFrame
            Contains the same original index of the features input and the 
            anomaly scores. 

        """

        # num_labels = (features_with_labels['human_label'] != -1).sum()
        # print(f'Running GP regression with {num_labels} training points')
        gp_output = self.update(features_with_labels)

        self.save_ml_scores(gp_output, features_with_labels)

        # print('GP min max',
        #       gp_output.trained_score.min(),
        #       gp_output.trained_score.max())
        return gp_output