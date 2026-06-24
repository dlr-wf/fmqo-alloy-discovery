import numpy as np
import os
import scipy as sp
import dimod
import sys
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from fmqo.analyse import distance_correlations
from sklearn.model_selection import train_test_split
from fastFM import als
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from fmqo.coding import (x_to_1hot_all0, decode_list_1hot_all0_to_x,
                         x_to_1hot_all0_flex_CGFM_c, decode_list_1hot_all0_flex_CGFM_c)
from fmqo.analyse import estimate_minimum_penalty_weights, rescale_qubo_mat


def blockPrint():# Block print
    sys.stdout = open(os.devnull, 'w')

def enablePrint():# Restore print
    sys.stdout = sys.__stdout__


class QUBO_FM_alloy_data():
    """
    Main class for Factorization Machine training and QUBO model generation for alloy optimization.

    This class orchestrates the complete workflow for multi-objective alloy optimization
    using Factorization Machines and simulated annealing optimization through QUBO formulation.
    It handles data loading, preprocessing, model training, and QUBO generation.

    It enables utilizing the Constraint-Guided Feature Mapping (CGFM) and the Data-Driven Tchebycheff Scalarization
    (DDTS) ansatzes.

    Attributes:
    -----------
    use_CGFM : bool
        Flag indicating whether CGFM (Canonical Geometric Framework Method) coordinates are used
    c_env : object
        Coordinate environment for polar/Cartesian transformations
    id : int
        Unique identifier for the experiment/run
    inputf : str
        Path to input data file
    N_elem : int
        Number of elements in the alloy system
    N_bits : int
        Number of bits used for binary encoding
    penalties : list
        Penalty factors for constraint handling
    target_property : list or str
        Target properties to optimize
    dict_opt_type : dict
        Optimization types for each target property
    dict_tp_weights : dict
        Weights for each target property in multi-objective optimization
    Q_ii_mean : float
        Mean of diagonal QUBO coefficients
    Q_ij_mean : float
        Mean of off-diagonal QUBO coefficients
    encoder : function
        Encoding function for converting continuous values to binary
    feature_scaling_type : str
        Type of feature scaling ('minmax' or 'std')
    DDTS_utopia_param_1 : float
        Parameter for DDTS utopia method
    decoder : function
        Decoding function for converting binary back to continuous values
    x_intervals : array-like
        Value intervals for each element's composition
    rand_array : list
        Random seeds for reproducible results
    n_iter : int
        Number of iterations for Factorization Machine training
    n_trials_optuna : int
        Number of Optuna optimization trials
    fm_init_stdev : float
        Initialization standard deviation for FM parameters
    fm_rank : int
        Factorization rank for FM models
    fm_l2_reg_w : float
        L2 regularization for weight parameters in FM
    fm_l2_reg_V : float
        L2 regularization for factor vectors in FM
    fm_init_stdev_Optuna_UpperLim : float
        Upper limit for Optuna optimization of init_stdev
    fm_l2_reg_w_Optuna_UpperLim : float
        Upper limit for Optuna optimization of l2_reg_w
    fm_l2_reg_V_Optuna_UpperLim : float
        Upper limit for Optuna optimization of l2_reg_V
    only_constraints : bool
        Flag for constraint-only QUBO generation
    optimize_training : bool
        Flag for enabling hyperparameter optimization
    Y_raw : list
        Raw target property values

    Notes:
    ------
    - Integrates Factorization Machine training with QUBO model generation
    - Supports both standard and CGFM coordinate systems
    - Handles multi-objective optimization with weighted objectives according to the advanced DDTS scalarization
    or standard Weighted-Sum scalarization
    - Provides comprehensive logging and configuration management
    - Uses Optuna for automated hyperparameter optimization
    - Supports both fixed and adaptive parameter training

    """

    def __init__(self, data_file, target_property, dict_opt_type, dict_tp_weights,
                 coding_environment, N_elem=12, N_bits=8, penalty_factors=[],feature_scaling_type = 'minmax',DDTS_utopia_param_1 = 1.1,
                 encoder=x_to_1hot_all0, x_intervals = [[0., 100.]], rand_array=[26,11,87],
                 fm_rank=3, fm_init_stdev=0.1, fm_l2_reg_w=0.1, fm_l2_reg_V=0.5, n_iter=2000,
                 optimize_training = True, n_trials_optuna=50, id=0):
        """
                Initialize the QUBO_FM_alloy_data class with all necessary parameters.

                Parameters:
                -----------
                data_file : str
                    Path to the input data CSV file
                target_property : list or str
                    Target properties to optimize (e.g., ['TC', 'RHO'])
                dict_opt_type : dict
                    Dictionary specifying optimization types for each target property
                dict_tp_weights : dict
                    Dictionary of weights for multi-objective optimization
                coding_environment : object
                    Coordinate environment for CGFM/Cartesian transformations
                N_elem : int, optional
                    Number of elements in alloy system (default: 12)
                N_bits : int, optional
                    Number of bits for binary encoding (default: 8)
                penalty_factors : list, optional
                    Penalty factors for constraint handling (default: [])
                feature_scaling_type : str, optional
                    Type of feature scaling ('minmax' or 'std', default: 'minmax')
                DDTS_utopia_param_1 : float, optional
                    Parameter for automatic determination of the DDTS utopia point (default: 1.1)
                encoder : function, optional
                    Encoding function for continuous to binary conversion (default: x_to_1hot_all0)
                x_intervals : array-like, optional
                    Value intervals for each element (default: [[0., 100.]])
                rand_array : list, optional
                    Random seeds for reproducibility (default: [26,11,87])
                fm_rank : int, optional
                    Factorization rank for FM models (default: 3)
                fm_init_stdev : float, optional
                    Initialization standard deviation for FM parameters (default: 0.1)
                fm_l2_reg_w : float, optional
                    L2 regularization for weight parameters (default: 0.1)
                fm_l2_reg_V : float, optional
                    L2 regularization for factor vectors (default: 0.5)
                n_iter : int, optional
                    Number of iterations for FM training (default: 2000)
                optimize_training : bool, optional
                    Enable hyperparameter optimization (default: True)
                n_trials_optuna : int, optional
                    Number of Optuna optimization trials (default: 50)
                id : int, optional
                    Experiment identifier (default: 0)
                """

        # Initialize flags and environment
        self.use_CGFM = False # later changed to True, if data is loaded and converted to CGFM coordinates
        self.c_env = coding_environment
        self.c_env.print()

        # Store configuration
        self.id = id
        self.inputf = data_file
        self.N_elem = N_elem
        self.N_bits = N_bits

        # Store optimization parameters
        self.penalties = penalty_factors
        self.target_property = target_property
        self.dict_opt_type = dict_opt_type
        self.dict_tp_weights = dict_tp_weights

        # Initialize QUBO coefficient statistics
        self.Q_ii_mean = 0.0
        self.Q_ij_mean = 0.0

        # Install selected encoder and set scaling parameters
        self.encoder = encoder
        self.feature_scaling_type = feature_scaling_type #'std' or 'minmax'
        self.DDTS_utopia_param_1 = DDTS_utopia_param_1

        # Set decoder function
        if self.encoder == x_to_1hot_all0:
            self.decoder = decode_list_1hot_all0_to_x
        if self.encoder == x_to_1hot_all0_flex_CGFM_c:
            self.decoder = decode_list_1hot_all0_flex_CGFM_c

        # Handle x_intervals configuration
        self.x_intervals = x_intervals
        if len(x_intervals) != self.N_elem:
            self.x_intervals = np.array(list(x_intervals) * self.N_elem)

        # Store random seeds and training parameters
        self.rand_array = rand_array
        self.n_iter = n_iter
        self.n_trials_optuna = n_trials_optuna
        self.fm_init_stdev = fm_init_stdev
        self.fm_rank = fm_rank
        self.fm_l2_reg_w = fm_l2_reg_w
        self.fm_l2_reg_V = fm_l2_reg_V
        self.fm_init_stdev_Optuna_UpperLim = fm_init_stdev
        self.fm_l2_reg_w_Optuna_UpperLim =   fm_l2_reg_w
        self.fm_l2_reg_V_Optuna_UpperLim =   fm_l2_reg_V

        # Store boolean flags about FM training hyperparameter optimization
        self.optimize_training = optimize_training

        # Initialize target property storage
        self.Y_raw = []
        self.grid_points=[]


    def optimize_hp_fm(self, trial):
        """
        Optimize hyperparameters for Factorization Machine using Optuna Bayesian optimization.

        This function suggests hyperparameter values for Factorization Machine training
        using Optuna's Bayesian optimization framework and evaluates them through training.

        Parameters:
        -----------
        trial : optuna.trial.Trial
            Optuna trial object containing parameter suggestions and evaluation interface

        Returns:
        --------
        float
            (1-R²) score (minimized) for Optuna optimization framework

        Notes:
        ------
        - Optimizes 4 key hyperparameters for Factorization Machine:
          * rank: Factorization rank (fixed to single value)
          * init_stdev: Initialization standard deviation
          * l2_reg_w: L2 regularization for weight parameters
          * l2_reg_V: L2 regularization for factor vectors
        - Uses Optuna's TPESampler for efficient hyperparameter search
        - Returns (1-R²) score to minimize (higher R² = better performance)
        - Includes commented examples of optimal parameter combinations

        Algorithm:
        ----------
        1. Suggest hyperparameter values within specified bounds
        2. Train Factorization Machine with suggested parameters
        3. Evaluate performance on test set
        4. Return (1-R²) score for minimization

        """

        #x0 = trial.suggest_int('x0', self.fm_rank, self.fm_rank)
        x0 = trial.suggest_int('x0', 6, 6)
        x1 = trial.suggest_float('x1', 0., self.fm_init_stdev_Optuna_UpperLim) #0.5)#
        x2 = trial.suggest_float('x2', 0., self.fm_l2_reg_w_Optuna_UpperLim) #0.5)#
        x3 = trial.suggest_float('x3', 0., self.fm_l2_reg_V_Optuna_UpperLim) #0.5)#

        return self.training_fom(x0, x1, x2, x3)

    def training_fom(self, fm_rank, fm_init_stdev, fm_l2_reg_w, fm_l2_reg_V):
        """
        Train Factorization Machine with specified hyperparameters and evaluate performance.

        This function trains a Factorization Machine model with given hyperparameters
        and evaluates its performance on training, validation, and test sets.

        Parameters:
        -----------
        fm_rank : int
            Factorization rank for the FM model
        fm_init_stdev : float
            Initialization standard deviation for FM parameters
        fm_l2_reg_w : float
            L2 regularization for weight parameters
        fm_l2_reg_V : float
            L2 regularization for factor vectors

        Returns:
        --------
        float
            (1-R²) score (minimized) for Optuna optimization framework

        Notes:
        ------
        - Performs two-stage training: first with search_tpoint=True to find optimal iterations
        - Then trains with optimal iteration count and search_tpoint=False
        - Stores R² scores for training, validation, and test sets
        - Returns (1-R²) score to minimize (higher R² = better performance)
        - Uses self.current_tp to determine which target property to optimize

        Algorithm:
        ----------
        1. Perform first training stage to find optimal number of iterations
        2. Perform second training stage with optimal iterations
        3. Calculate and store R² scores for all datasets
        4. Return (1-R²) score for optimization

        Example:
        --------
        For parameters rank=10, init_stdev=0.39, l2_reg_w=2.47, l2_reg_V=0.009:
        - Trains FM model and achieves R² ≈ 0.977 on validation set
        - Returns (1-R²) score for minimization
        """

        tp = self.current_tp

        # First stage: find optimal number of iterations
        train_iter = self.train_fm(tp=tp,
                               n_iter=self.n_iter,
                               init_stdev=fm_init_stdev,
                               rank=fm_rank,
                               l2_reg_w=fm_l2_reg_w,
                               l2_reg_V=fm_l2_reg_V,
                               search_tpoint=True)

        # Second stage: train with optimal iterations
        self.train_fm(tp=tp,
                    n_iter=train_iter,
                    init_stdev=fm_init_stdev,
                    rank=fm_rank,
                    l2_reg_w=fm_l2_reg_w,
                    l2_reg_V=fm_l2_reg_V,
                    search_tpoint=False)

        return 1.0 - self.r2_score_val  # this return value is to be minimized


    def run_to_qubo(self):
        """
            Execute complete pipeline from data preparation to QUBO model generation.

            This function orchestrates the entire workflow: data preparation, hyperparameter
            optimization, Factorization Machine training, and QUBO model generation for
            quantum optimization.

            Parameters:
            -----------
            None

            Returns:
            --------
            None
                Modifies instance variables in-place and generates QUBO model

            Notes:
            ------
            - Prepares training data for each target property
            - Optimizes hyperparameters using Optuna for each target property
            - Trains Factorization Machine models for each target property
            - Generates QUBO model with constraints for simulated annealing optimization
            - Uses self.rand_array for random seeds to ensure reproducibility
            - Supports both automated hyperparameter optimization and fixed parameters

            Algorithm:
            ----------
            1. Prepare training data using prep_training()
            2. For each target property:
               - Optimize hyperparameters using Optuna if optimize_training=True
               - Train Factorization Machine with optimized/fixed parameters
            3. Generate QUBO model with constraints using generate_qubo_w_const()

            Example:
            --------
            Complete workflow for multi-objective optimization:
            - Loads data from CSV file
            - Optimizes 4 hyperparameters for each of 3 target properties
            - Trains 3 FM models
            - Generates QUBO model for quantum optimization
            """

        # generate the QUBO model using each target property, min/max directions and respective weights

        self.prep_training(val_size=0.2, test_size=0.2, rand1=self.rand_array[0], rand2=self.rand_array[1])
        self.dict_fm = {}

        print('Prepare Optuna with seed:', self.rand_array[2])

        # Optimize hyperparameters and train models for each target property
        for tp in self.target_property:
            if self.optimize_training:
                self.current_tp = tp
                blockPrint()
                optuna_sampler = TPESampler(seed=self.rand_array[2])
                study = optuna.create_study(sampler=optuna_sampler)
                study.optimize(self.optimize_hp_fm, n_trials=self.n_trials_optuna)
                enablePrint()
                print(tp+'- optimized FM parameters:', study.best_params)

                # Store optimized parameters
                self.fm_rank       = study.best_params['x0']
                self.fm_init_stdev = study.best_params['x1']
                self.fm_l2_reg_w   = study.best_params['x2']
                self.fm_l2_reg_V   = study.best_params['x3']
            else:
                # Use fixed parameters
                self.fm_rank = self.fm_rank
                self.fm_init_stdev = self.fm_init_stdev
                self.fm_l2_reg_w = self.fm_l2_reg_w
                self.fm_l2_reg_V = self.fm_l2_reg_V

            # Train Factorization Machine models
            train_iter = self.train_fm(tp=tp,
                                       n_iter=self.n_iter,
                                       init_stdev=self.fm_init_stdev,
                                       rank=self.fm_rank,
                                       l2_reg_w=self.fm_l2_reg_w,
                                       l2_reg_V=self.fm_l2_reg_V,
                                       search_tpoint=True)
            self.train_fm(tp=tp,
                          n_iter=train_iter,
                          init_stdev=self.fm_init_stdev,
                          rank=self.fm_rank,
                          l2_reg_w=self.fm_l2_reg_w,
                          l2_reg_V=self.fm_l2_reg_V,
                          search_tpoint=False)

        # Generate final QUBO model
        self.generate_qubo_w_const()


    def scale_features_and_set_Y(self, to_scale, type='minmax'):
        """
            Scale target features using specified normalization method and identify extreme values.

            This function applies feature scaling to target values using either min-max or standard
            normalization, and identifies the indices of minimum and maximum values for each target.

            Parameters:
            -----------
            to_scale : array-like
                Target values to be scaled
            type : str, optional
                Scaling method to use ('minmax' or 'std', default: 'minmax')

            Notes:
            ------
            - Supports two scaling methods: min-max normalization and standardization (z-score)
            - Min-max scaling: (x - min) / (max - min) maps values to [0, 1]
            - Standardization: (x - mean) / std maps values to mean=0, std=1
            - Identifies indices of minimum and maximum values for each target dimension
            - Prints detailed statistics before and after scaling for verification
            - Stores scaled values in self.Y and extremum indices in self.max_Y_index and self.min_Y_index

            Warning:
            --------
            - Modifies self.Y, self.max_Y_index, and self.min_Y_index in-place
            """

        print('do rescaling, type=',type)

        if type == 'minmax':
            # Apply min-max normalization: (x - min) / (max - min)
            print('min, max (raw):', np.min(to_scale, axis=0), np.max(to_scale, axis=0))
            self.Y = (to_scale - np.min(to_scale, axis=0)) / (np.max(to_scale, axis=0) - np.min(to_scale, axis=0))
            print('min, max (scaled):', np.min(self.Y, axis=0), np.max(self.Y, axis=0))

            # Find indices of maximum and minimum values for each target
            self.max_Y_index = np.argmax(self.Y, axis=0)
            self.min_Y_index = np.argmin(self.Y, axis=0)
            print('min_Y_index:', self.min_Y_index)
            print('max_Y_index:', self.max_Y_index)

        if type == 'std':
            print('min, max, mean, std (raw):', np.min(to_scale, axis=0), np.max(to_scale, axis=0), np.mean(to_scale, axis=0), np.std(to_scale, axis=0))
            # Apply standardization: (x - mean) / std
            self.Y = (to_scale - np.mean(to_scale, axis=0)) / np.std(to_scale, axis=0)
            print('min, max, mean, std (scaled):', np.min(self.Y, axis=0), np.max(self.Y, axis=0), np.mean(self.Y, axis=0), np.std(self.Y, axis=0))

            # Find indices of maximum and minimum values for each target
            self.max_Y_index = np.argmax(self.Y, axis=0)
            self.min_Y_index = np.argmin(self.Y, axis=0)
            print('min_Y_index:', self.min_Y_index)
            print('max_Y_index:', self.max_Y_index)

        return 0


    def load_data_from_file_m_obj(self,  data_columns=[]):
        """
            Load and preprocess multi-objective data from CSV file.

            Only used in case of not using the CGFM ansatz.

            This function reads data from a CSV file, selects relevant columns, removes
            incomplete or duplicate entries, and prepares the data for machine learning
            training by organizing features and targets appropriately.

            Parameters:
            -----------
            data_columns : list, optional
                List of column indices to use as input features (default: [])
                If empty, uses all available columns up to N_elem

            Returns:
            --------
            None
                Modifies instance variables in-place: self.data_columns, self.interest_list,
                self.data_chronology_df, self.X, self.Y_raw, self.init_data_set_size,
                and calls self.scale_features_and_set_Y()

            Notes:
            ------
            - Reads data from CSV file with flexible separator detection (comma or tab)
            - Handles both single and multiple target properties
            - Removes rows with empty target values and NaN entries
            - Maintains data chronology for tracking purposes
            - Prepares features (X) and raw targets (Y_raw) for further processing
            - Applies feature scaling to target properties Y

            Warning:
            --------
            - Modifies self.data_columns, self.interest_list, self.data_chronology_df,
              self.X, self.Y_raw, self.init_data_set_size in-place
            - Target properties defined by self.target_property must exist in the CSV file
            - Data is permanently filtered and cleaned during this operation
            """

        # Determine which columns to use as input features
        self.data_columns = [i for i in range(self.N_elem)]
        if data_columns != []:
            self.data_columns = data_columns

        # Read data from CSV file with flexible separator detection
        data = pd.read_csv(self.inputf, header=0, index_col=False, sep=',|\t')

        # Handle single target property string
        if isinstance(self.target_property, str):
            self.target_property = [self.target_property]

        # Identify columns of interest (features + targets)
        interest_list_X = [data.columns.to_list()[i] for i in self.data_columns]
        self.interest_list = list(np.concatenate((interest_list_X, self.target_property)))
        print(self.interest_list)

        # Reduce data to only relevant columns
        data = data[self.interest_list]
        print(data)

        # Remove rows with empty entries in target property columns and duplicates
        for tp in self.target_property:
            data = data[data[tp] != '']
        data = data.dropna(axis='rows')

        print(data.head())
        print(data.count())
        print(data.describe())

        # Initialize data chronology to track all data throughout processing
        self.data_chronology_df = data

        # Extract features and targets as numpy arrays
        self.X = data[interest_list_X].to_numpy()
        self.Y_raw = data[self.target_property].to_numpy()
        self.init_data_set_size = len(self.X)

        # Normalize target property values using specified scaling method
        self.scale_features_and_set_Y(to_scale=self.Y_raw, type=self.feature_scaling_type)


    def load_data_from_file_convert_to_CGFM(self, data_columns=[]):
        """
            Load data from CSV file and convert to CGFM (here polar) coordinates for CGFM ansatz.

            This function is called (instead of load_data_from_file_m_obj) when the CGFM ansatz is utilized.
            It reads data from a CSV file, converts Cartesian coordinates to
            CGFM coordinates using the CGFM (Canonical Geometric Framework Method) approach,
            and prepares the data for FM training based on the dataset in CGFM coordinate representation.

            Parameters:
            -----------
            data_columns : list, optional
                List of column indices to use as input features (default: [])
                If empty, uses all available columns up to N_elem+1

            Returns:
            --------
            None
                Modifies instance variables in-place: self.use_CGFM, self.data_columns,
                self.interest_list, self.data_chronology_df, self.X, self.Y_raw,
                self.init_data_set_size, and calls self.scale_features_and_set_Y()

            Notes:
            ------
            - Specifically designed for CGFM ansatz which works here on polar coordinate representation
            - Requires N_elem+1 Cartesian coordinates to map to N_elem CGFM coordinates
            - Reads data from CSV file with flexible separator detection (comma or tab)
            - Handles both single and multiple target properties
            - Converts Cartesian ratios to CGFM coordinates using coordinate environment
            - Removes incomplete or duplicate entries from the dataset
            - Maintains data chronology for tracking purposes

            Algorithm:
            ----------
            1. Enable CGFM mode (self.use_CGFM = True)
            2. Determine required number of Cartesian coordinates (N_elem+1)
            3. Read data from CSV file with automatic separator detection
            4. Convert single target property string to list if needed
            5. Identify all columns of interest (features + targets)
            6. Filter data to only include relevant columns
            7. Remove rows with empty target values and NaN entries
            8. Store complete data history in chronology dataframe
            9. Extract features and convert to CGFM coordinates using c_env
            10. Extract raw targets as numpy arrays
            11. Store initial dataset size
            12. Apply feature scaling to target properties

            Warning:
            --------
            - Requires self.c_env (coordinate environment) to be initialized
            - Modifies self.use_CGFM, self.data_columns, self.interest_list,
              self.data_chronology_df, self.X, self.Y_raw, self.init_data_set_size in-place
            - Target properties must exist in the CSV file
            - Data is permanently filtered and converted during this operation
            """

        self.use_CGFM = True

        # Determine required number of Cartesian coordinates for CGFM conversion
        self.data_columns = [i for i in range(self.N_elem + 1)]
        # it needs self.N_elem + 1 Cartesian coordinate columns to translate to self.N_elem CGFM coordinates

        if data_columns != []:
            self.data_columns = data_columns

        # Read data from CSV file with flexible separator detection
        data = pd.read_csv(self.inputf, header=0, index_col=False, sep=',|\t')

        # Handle single target property string
        if isinstance(self.target_property, str):
            self.target_property = [self.target_property]

        # Identify columns of interest (features + targets)
        interest_list_X = [data.columns.to_list()[i] for i in self.data_columns]
        self.interest_list = list(np.concatenate((interest_list_X, self.target_property)))
        print(self.interest_list)

        # Reduce data to only relevant columns
        data = data[self.interest_list]
        # print(data.count())

        # Remove rows with empty entries in target property columns and duplicates
        for tp in self.target_property:
            data = data[data[tp] != '']
        data = data.dropna(axis='rows')

        print(data.head())
        print(data.count())
        print(data.describe())

        # Initialize data chronology to track all data throughout processing
        self.data_chronology_df = data

        # Extract features and convert to CGFM coordinates
        self.X = data[interest_list_X].to_numpy()
        print('qubo.X[-1]:', self.X[-1])

        # Store initial dataset size
        self.init_data_set_size = len(self.X)

        # Extract raw targets as numpy arrays
        self.Y_raw = data[self.target_property].to_numpy()

        # Normalize target property values using specified scaling method
        self.scale_features_and_set_Y(to_scale=self.Y_raw, type=self.feature_scaling_type)

        # Decide about keeping (e.g., randomized) CGFM cartesian coordinate assignment or use instead assignment
        # according to currently determined abs(Pearson coefficient) or distance-correlation ranking:
        p = np.random.rand()
        if p < self.c_env.p_smart:
            print('Change to correlation-related CGFM assignment.', p, self.c_env.p_smart)
            ranking = distance_correlations(self.X, self.Y)['abs_corr_sorting']
            print(ranking)
            self.c_env.set_cart_coord_assignment(ranking)
        else:
            print('Change not to correlation-related CGFM assignment.', p, self.c_env.p_smart)

        # Convert Cartesian ratios to CGFM coordinates using coordinate environment
        self.X = self.c_env.ratio_to_CGFM(self.X, self.N_elem + 1)


    def DDTS_transform_tp(self, utopias_dict, randomize_DDTS=False, info=True):
        """
        This function introduces the novel Data-Driven Tchebycheff Scalarization (DDTS) to the data set.

        The scalarization provides a new single objective and substitutes it for the existing multiple objectives.
        The transformation makes only sense in the MO scenario and allows for sampling the Pareto frontier also in
        cases of non-convex objectives:
        - weights: float array, to be defined for each target property to scan the frontier, sum(weights) has to be 1.0
        - utopia:  float array, to be given for each target property with the utopias_dict dict
        - self.DDTS_utopia_param_1: parameter to automatically set the utopia point based on the existing dataset,
          e.g., self.DDTS_utopia_param_1 = 1.1 means the k'th value of utopia point is defined 10 % off the currently
          best value of the k'th target property
        """

        n_tp = len(self.target_property)
        weight_sum = 1.0
        prefactor = np.array([(-1.0) ** int(self.dict_opt_type[tp] == 'max') for tp in self.target_property])
        # prefactor = -1, if tp is to be maximized

        ####################################
        # Step 1: Setting the utopian point
        ####################################

        # option A: activate in case the predefined utopia point shall be used
        # utopia = [utopias_dict[tp] for tp in self.target_property]

        # option B: activate in case the utopia point shall be defined automatically based on the current dataset
        if self.feature_scaling_type == 'std':
            utopia = self.DDTS_utopia_param_1 * np.array([prefactor[i] * np.min(prefactor[i] * self.Y[:, i]) for i in range(n_tp)])
        else:
            print('Error: usage of self.feature_scaling_type == \'std\' is required.')
            raise Exception("Stopping execution due to invalid condition")

        print('DDTS utopia:', utopia)

        ####################################
        # Step 2: Setting the Pareto weights
        ####################################

        # Draw random weights which properly sum to 1.0, if flag randomize_DDTS is set
        if randomize_DDTS:
            print('Use randomized DDTS weights.')
            weights = self.generate_random_weights(num_tp=n_tp)

            self.dict_tp_weights = {tp: weights[i_tp] for i_tp, tp in enumerate(self.target_property)}
            print('DDTS weights:', self.dict_tp_weights)

        # Else use pre-given weights stored in self.dict_tp_weights. The weights are normalized to sum to 1.0.
        else:
            print('Use external DDTS weights.')
            weights = np.array([self.dict_tp_weights[tp] for tp in self.target_property])
            weights = weights / np.sum(weights)
            print('DDTS weights:', weights)

        if not (len(utopia) == len(weights) == len(self.target_property)):
            print('Improper DDTS dimensions.')
            raise Exception("Stopping execution due to invalid condition")


        # extend parameters to full Y data dimensionality
        weights = np.ones_like(self.Y) * weights
        utopia = np.ones_like(self.Y) * utopia

        ####################################
        # Step 3: Executing the DDTS
        ####################################

        small_int = 0
        # The parameter small_int may be set to larger zero in order to discriminate weak Pareto optimal solutions.
        # In the studied multiphase alloy optimization scenarios, this was not needed.

        # Determine the scalarized single objective value according to the DDTS processing:
        term_c = np.sum(prefactor * (self.Y - utopia), axis=1)
        term_0 = np.max(weights * prefactor * (self.Y - utopia), axis=1)
        DDTS_tp = term_0 + small_int * term_c

        # Switch from multi-objective to single-objective by overwriting the multi-objective objects with the single
        # DDTS objective terms indicated by 'DDTS'

        self.target_property = ['DDTS']      # the new DDTS target property
        self.Y = np.array([DDTS_tp]).T            # the new DDTS transformed single objective values
        if info:
            print(self.Y)

        # keep the original Pareto weights for restoring in the next iteration
        self.dict_tp_weights_for_reset = self.dict_tp_weights

        self.dict_tp_weights = {'DDTS': 1.0} # the new DDTS Pareto weight is always 1.0 (single-objective)
        self.dict_opt_type = {'DDTS': 'min'} # the scalarized problem is a minimization problem by definition

        # normalize DDTS target property
        if info:
            print(np.min(self.Y, axis=0), np.max(self.Y, axis=0))
        self.scale_features_and_set_Y(to_scale=self.Y, type=self.feature_scaling_type)

        self.max_alloy_design = self.X_enc[self.max_Y_index]
        self.min_alloy_design = self.X_enc[self.min_Y_index]
        # the bit strings provide a test measure of the FM performance
        if info:
            print(np.min(self.Y, axis=0), np.max(self.Y, axis=0))
            print('DDTS max_Y_index, max_alloy_design:',self.max_Y_index,self.max_alloy_design)
            print('DDTS min_Y_index, min_alloy_design:',self.min_Y_index,self.min_alloy_design)
        return 0


    def generate_random_weights(self, num_tp, param=0.25, weight_sum=1.0):
        """
        Generate random weight vectors with either biased or balanced concentration distributions.

        This function creates random weight vectors (typically for multi-objective optimization)
        using two different strategies: one biased toward large single concentrations and
        another that promotes balanced distributions.

        Parameters:
        -----------
        num_tp : int
            Number of target properties (dimensions of weight vector)
        param : float, optional
            Probability threshold for choosing weight generation strategy (default: 0.25)
        weight_sum : float, optional
            Sum that all weights should add up to (default: 1.0)

        Returns:
        --------
        list
            Randomly generated weight vector with specified sum

        Notes:
        ------
        - Uses two distinct strategies for weight generation:
          * Strategy 1 (M1): Biased toward large single concentrations (probability param)
          * Strategy 2 (M2): Balanced concentrations with low probability of large single values
        - Strategy 1: Randomly assigns weights sequentially, ensuring sum constraint
        - Strategy 2: Uses random division method on a line segment, then shuffles
        - Weights are guaranteed to sum to weight_sum
        - Both strategies produce valid weight vectors for multi-objective optimization

        Algorithm:
        ----------
        Strategy 1 (M1 - Biased):
        1. Generate random weights sequentially
        2. For each position except last, assign random value respecting remaining sum
        3. Assign last position to meet exact sum requirement

        Strategy 2 (M2 - Balanced):
        1. Create random tick positions on a line from 0 to weight_sum
        2. Calculate differences between consecutive ticks as weights
        3. Shuffle final weights to randomize order

        Example:
        --------
        For num_tp=3, param=0.25, weight_sum=1.0:
        - With 25% probability: Generates weights like [0.7, 0.2, 0.1] (large single value)
        - With 75% probability: Generates weights like [0.3, 0.4, 0.3] (balanced)

        Notes:
        --------
        - Requires numpy (np) to be imported
        - Weights are always non-negative and sum to weight_sum
        - Strategy selection is stochastic based on param value
        - Used primarily for multi-objective Pareto optimization weight generation
        """

        if np.random.rand() < param:
            # M1: biased towards large single concentrations
            weights = [0.0] * num_tp
            w_ind = np.arange(num_tp)
            np.random.shuffle(w_ind)
            for c_i in w_ind[0:-1]:
                weights[c_i] = np.random.random() * (weight_sum - np.sum(weights))
            weights[w_ind[-1]] = weight_sum - np.sum(weights)
        else:
            # M2: balanced concentrations, large single concentrations very unlikely
            weights = [0.0] * num_tp
            num_ticks = num_tp + 1
            pos_ticks = np.zeros(num_ticks)
            pos_ticks[1:-1] = np.random.random(num_ticks - 2) * weight_sum
            pos_ticks[-1] = weight_sum
            pos_ticks = np.sort(pos_ticks)
            for c_i in range(num_tp):
                weights[c_i] = pos_ticks[c_i + 1] - pos_ticks[c_i]
            np.random.shuffle(weights)

        return weights


    def DDTS_reset_tp(self, target_property, dict_opt_type):
        """
        This function must be called in order to reset the original target property instructions given initial to the
        AL loop when initiating once the QUBO object
        The Y array does not have to be refreshed as new iterations always start from the Y_raw data, which is left
        unchanged by the DDTS transformation. (If a solution has been found, and the augmentation function is then called)
        Can also be called when the DDTS method is not used in advance.
        """

        self.target_property = target_property
        self.dict_tp_weights = self.dict_tp_weights_for_reset
        self.dict_opt_type = dict_opt_type
        print('Reset original target property instructions.')


    def reset_scaled_mo_Y_from_DDTS(self):
        # restore Y to multi-objetive using the Y_raw data, in case the optimization didn't find any result
        # (as done else after the augmentation step)
        self.scale_features_and_set_Y(to_scale=self.Y_raw, type=self.feature_scaling_type)


    def augment_raw_data_2(self, new_data, target_property='', use_CGFM=False):
        """
        This function adds the new data point(s) to the optimization chronology and then takes over new data
        points (found as optimal solutions) into the existing dataset.
        Further, the currently applied coordinate assignments of the CGFM ansatz (if used) are reshuffled in
        preparation of the next AL iteration.
        """

        if isinstance(self.target_property, str):
            self.target_property = [self.target_property]

        # Processing depend on the use of the CGFM. The chronology only stores the data represented in physical
        # alloy fractions:
        if not use_CGFM:
            new_data_df = new_data
            self.data_chronology_df = pd.concat([self.data_chronology_df, new_data_df], ignore_index=True, sort=False)
            interest_list_X = [new_data_df.columns.to_list()[i] for i in self.data_columns]
            X_new = new_data_df[interest_list_X].to_numpy()
            Y_raw_new = new_data_df[target_property].to_numpy()
        else:
            X_new = new_data[:, 0:self.N_elem]
            Y_raw_new = new_data[:, self.N_elem:]

            for_chron = pd.DataFrame(
                np.concatenate((self.c_env.CGFM_to_ratio(X_new, dim_x=self.N_elem+1), [fom for fom in Y_raw_new]), axis=1),
                columns=self.interest_list)
            self.data_chronology_df = pd.concat([self.data_chronology_df, for_chron], ignore_index=True, sort=False)

        print('old data shape(X):', np.shape(self.X))
        print('old data shape(Y_raw):', np.shape(self.Y_raw))
        print('Update existing data with new data point(s).')

        self.X = np.concatenate((self.X, X_new), axis=0) # if active, it's in CGFM coordinates

        self.Y_raw = np.concatenate((self.Y_raw, Y_raw_new), axis=0)
        print('merged data shape(X):', np.shape(self.X))
        print('merged data shape(Y_raw):', np.shape(self.Y_raw))


        # for external checkpoint filing
        self.Y_raw_new = Y_raw_new

        # normalize target property values ---
        self.scale_features_and_set_Y(to_scale=self.Y_raw, type=self.feature_scaling_type)

        print('Data update done.')

        # Reshuffle the variable coordinate assignments for the CGFM (preparing next AL iteration)
        if use_CGFM:
            self.shuffle_CGFM_mapping()




    def shuffle_CGFM_mapping(self):
        """This function shuffles the coordinate assignments which can be variably defined for the CGFM ansatz."""

        print('Introduction of new CGFM<>cartesian mappings:')
        X_orig = self.c_env.CGFM_to_ratio(self.X, dim_x=self.N_elem+1)

        # Decide about shuffling CGFM cartesian coordinate assignment (probability 1.-p) or using instead assignments
        # according to currently determined abs(Pearson coefficient) or distance-correlation ranking (probability p):
        p = np.random.rand()
        if p < self.c_env.p_smart:
            print('Change to correlation-related CGFM assignment.', p, self.c_env.p_smart)
            ranking =distance_correlations(X_orig, self.Y)['abs_corr_sorting']
            print(ranking)
            self.c_env.set_cart_coord_assignment(ranking)
        else:
            print('Change to shuffled CGFM assignment.', p, self.c_env.p_smart)
            self.c_env.shuffle_cart_coord()
            self.c_env.shuffle_CGFM_coord()

        self.X = self.c_env.ratio_to_CGFM(X_orig, dim_x=self.N_elem + 1)
        self.c_env.print()
        print('..done.')


    def rescale_bitstring_to_feas(self, merge_bin, scale_to_value, mode, encoder=x_to_1hot_all0, info=False):
        """
        Rescale encoded bitstring data to achieve desired phase fraction sum value = 100% while
        maintaining one-hot feasibility.

        This function adjusts binary-encoded multiphase composition data to ensure the sum of phases
        equals a specified target value (typically 100%), using either targeted or random
        adjustment strategies.

        Parameters:
        -----------
        merge_bin : array-like
            Binary bitstring representation of composition data, each element of merge_bin represents
            a phase fraction of a multiphase alloy composition
        scale_to_value : float
            Target sum value that components should achieve (e.g., 100.0 for percentages)
        mode : str
            Rescaling mode: 'scale_highest' or 'scale_random'
        encoder : function, optional
            Encoding function used for bitstring conversion (default: x_to_1hot_all0)
        info : bool, optional
            Whether to print detailed information during rescaling process (default: False)

        Returns:
        --------
        tuple
            - X_i_on_grid: Rescaled continuous phase fraction values
            - merge_bin: Updated binary bitstring with adjusted values

        Notes:
        ------
        - Converts binary representation back to continuous values for adjustment
        - Two modes available:
          * 'scale_highest': Adjusts only the fraction with highest value
          * 'scale_random': Randomly adjusts fractions until target sum is achieved
        - Maintains encoding precision limits and feasibility constraints
        - Works with different encoder types (binary or one-hot)
        - Ensures final sum equals exactly scale_to_value

        Algorithm:
        ----------
        Strategy 1 ('scale_highest'):
        1. Decode binary to continuous values
        2. Calculate difference from target sum
        3. Adjust only the largest fraction to compensate
        4. Update binary representation accordingly

        Strategy 2 ('scale_random'):
        1. Decode binary to continuous values
        2. Calculate difference from target sum
        3. Randomly select fractions to adjust in small increments
        4. Continue until sum reaches target value
        5. Maintain feasibility constraints during adjustments

        Example:
        --------
        For composition [25.5, 30.2, 44.3] aiming for sum=100:
        - 'scale_highest': Adjusts the largest value (44.3) to reach sum=100
        - 'scale_random': Distributes adjustment across multiple fractions
        """


        # According to the encoding and the related precision limit, a rescaling of the encoded data to an aspired
        # sum value (e.g. 100%) might be adequate.

        # Define bit position ranges for each element
        parts = [[k * self.N_bits, (k + 1) * self.N_bits - 1] for k in range(self.N_elem)]

        # Decode binary representation back to continuous values
        X_i_on_grid = self.decoder(chr_parts=parts, bit_array_list=[merge_bin], boundaries=self.x_intervals)[0]
        if info:
            print('merge_bin', merge_bin)
            print('X_i_on_grid', X_i_on_grid)

        # Calculate difference from target sum
        delta = scale_to_value - np.sum(X_i_on_grid)

        if info:
            print('delta', delta)

        if mode == 'scale_highest':
        # To keep it simple, here only the data compound (element) with
        # the highest value is rescaled to achieve the defined scale_to_value:
            if delta != 0.0:
                # Find index of component with highest value
                index_to_rescale_value = np.argmax(X_i_on_grid)
                if info:
                    print('index_to_rescale_value', index_to_rescale_value)

                # Encode adjusted value back to binary
                rescaled_bits = encoder(X_i_on_grid[index_to_rescale_value] + delta, N=self.N_bits,
                                        bound=self.x_intervals[index_to_rescale_value])
                if info:
                    print('rescaled_bits', rescaled_bits)

                # Update binary representation
                merge_bin[parts[index_to_rescale_value][0]: parts[index_to_rescale_value][1] + 1] = rescaled_bits

                if info:
                    print('merge_bin', merge_bin)

                # Update continuous values
                d_vec = np.zeros_like(X_i_on_grid)
                d_vec[index_to_rescale_value] = delta
                X_i_on_grid = X_i_on_grid + d_vec

                if info:
                    print('X_i_on_grid', X_i_on_grid)

            else:
                if info: print('bitstring already properly scaled. Bitstring not changed.')


        if mode == 'scale_random':
            # Adaptions are introduced in portions randomly as long as the aspired scaling is achieved:

            # Calculate adjustment step size based on encoder type
            if encoder == x_to_1hot_all0:
                delta_portion = (self.x_intervals[0][1] - self.x_intervals[0][0]) / float(self.N_bits)
            else:
                print('Encoder Error', encoder)
                return {}

            if info:
                print('start random rescaling')

            # Initialize list of indices to adjust
            indexes_to_rescale_value = [i for i in range(len(X_i_on_grid))]
            np.random.shuffle(indexes_to_rescale_value)

            # Continue adjusting until target sum is achieved
            while not (-10**-8 < delta < 10**-8):
                if delta < 0.0:
                    # required to decrease

                    if info:
                        print('indexes_to_rescale_value:', indexes_to_rescale_value)

                    k = 0
                    # Find component that can be decreased by delta_portion
                    if info:
                        print(X_i_on_grid[indexes_to_rescale_value[k]] >= delta_portion)
                    while not X_i_on_grid[indexes_to_rescale_value[k]] >= delta_portion:
                        # draw new index until value can be reduced by one delta portion
                        k += 1

                    if info:
                        print('index_to_rescale_value', indexes_to_rescale_value[k])

                    # Encode adjusted value back to binary
                    rescaled_bits = encoder(X_i_on_grid[indexes_to_rescale_value[k]] - delta_portion, N=self.N_bits,
                                            bound=self.x_intervals[indexes_to_rescale_value[k]])

                    if info:
                        print('rescaled_bits', rescaled_bits)

                    # Update binary representation
                    merge_bin[parts[indexes_to_rescale_value[k]][0]: parts[indexes_to_rescale_value[k]][1] + 1] = rescaled_bits

                    if info:
                        print('merge_bin', merge_bin)

                    # Update continuous values
                    d_vec = np.zeros_like(X_i_on_grid)
                    d_vec[indexes_to_rescale_value[k]] = - delta_portion
                    X_i_on_grid = X_i_on_grid + d_vec

                    # Remove adjusted index from consideration
                    del indexes_to_rescale_value[k]

                if delta > 0.0:
                    # required to increase sum

                    if info:
                        print('indexes_to_rescale_value:', indexes_to_rescale_value)

                    k = 0
                    # Find component that can be increased by delta_portion
                    if info:
                        print(X_i_on_grid[indexes_to_rescale_value[k]] >= delta_portion)

                    while not X_i_on_grid[indexes_to_rescale_value[k]] <= scale_to_value - delta_portion:
                        # draw new index until value can be increase by one delta portion
                        k+=1
                    if info:
                        print('index_to_rescale_value', indexes_to_rescale_value[k])

                    # Encode adjusted value back to binary
                    rescaled_bits = encoder(X_i_on_grid[indexes_to_rescale_value[k]] + delta_portion, N=self.N_bits,
                                            bound=self.x_intervals[indexes_to_rescale_value[k]])
                    if info:
                        print('rescaled_bits', rescaled_bits)

                    # Update binary representation
                    merge_bin[parts[indexes_to_rescale_value[k]][0]: parts[indexes_to_rescale_value[k]][1] + 1] = rescaled_bits

                    if info:
                        print('merge_bin', merge_bin)

                    # Update continuous values
                    d_vec = np.zeros_like(X_i_on_grid)
                    d_vec[indexes_to_rescale_value[k]] = delta_portion
                    X_i_on_grid = X_i_on_grid + d_vec

                    # Remove adjusted index from consideration
                    del indexes_to_rescale_value[k]

                if info:
                    print('X_i_on_grid', X_i_on_grid)

                # Recalculate difference
                delta = scale_to_value - np.sum(X_i_on_grid)

                if info:
                    print('delta', delta)

        return X_i_on_grid, merge_bin


    def encode_data(self, encoder=x_to_1hot_all0, rescaling = False, info=False):
        """
            Encode raw data into binary representations using specified encoding scheme.

            This function converts continuous composition data into binary bitstrings using
            specified encoding methods, with optional rescaling and grid alignment.

            Parameters:
            -----------
            encoder : function, optional
                Encoding function to convert continuous values to binary representations
                (default: x_to_1hot_all0)
            rescaling : bool, optional
                Whether to rescale encoded data to sum to 100% (default: False)
            info : bool, optional
                Whether to print detailed information during encoding process (default: False)

            Returns:
            --------
            None
                Modifies self.X_enc and self.X_on_grid in-place with encoded data

            Notes:
            ------
            - Converts each row of raw data into binary bitstring representation
            - Uses specified encoder function for each element in the composition
            - Handles special cases for CGFM coordinate systems (suppresses rescaling)
            - Supports optional rescaling to ensure sum equals 100%
            - Stores both encoded binary representations and grid-aligned versions

            Algorithm:
            ----------
            1. Initialize empty list for encoded data and copy original data
            2. For each data row:
               - Encode first element using specified encoder
               - Concatenate encodings for all subsequent elements
               - Decode back to continuous values for grid alignment
               - Apply rescaling if requested and enabled
               - Store encoded binary representation
            3. Convert encoded list to numpy array
            4. Store maximum alloy design(s) for reference

            Warning:
            --------
            - Rescaling is automatically disabled when using CGFM coordinates (self.use_CGFM = True)
            """

        self.X_enc = []
        self.X_on_grid = np.copy(self.X)


        if info:
            print(self.grid_points)
            print(self.X, self.x_intervals)

        # Handle special case for enabled CGFM ansatz
        if self.use_CGFM:
            print('\nCaution: Rescaling of encoded data (to value sum(X) = 100 %) is suppressed, as CGFM coordinates are utilized!\n')
            rescaling = False

        if rescaling:
            print('\nCaution: Rescaling to value sum(X) = 100 % is applied to encoded input data!\n')

        # Process each data point
        for i_row, row in enumerate(self.X):
            # Encode first fraction

            merge_bin = encoder(row[0], N=self.N_bits, bound=self.x_intervals[0])
            # Concatenate encodings for remaining fractions
            for i_elem, elem in enumerate(row[1:]):
                merge_bin = np.concatenate(
                    (merge_bin, encoder(elem, N=self.N_bits, bound=self.x_intervals[i_elem + 1])))


            if info:
                print(i_row, row)

            # Define bit position ranges for each element
            parts = [[k * self.N_bits, (k + 1) * self.N_bits - 1] for k in range(self.N_elem)]

            # Decode back to continuous values for grid alignment
            # X_i_on_grid = self.decoder(parts, [merge_bin], self.x_intervals)[0]

            if rescaling:
                # According to the encoding and the related precision limit, a rescaling of the encoded data to an aspired
                # sum value (e.g. 100%) might be adequate. To keep it simple, here only the data compound (element) with
                # the highest value is rescaled to achieve the defined scale_to_value:

                scale_to_value = 100.0  # Caution with this value! It ensures proper alloy fractions summing to 100.0 %

                X_i_on_grid, merge_bin = self.rescale_bitstring_to_feas(merge_bin=merge_bin,
                                                                          scale_to_value=scale_to_value,
                                                                          mode='scale_random',
                                                                          encoder=encoder,
                                                                        info=info)

            # Store encoded binary representation
            self.X_enc.append(merge_bin)

        # Convert to numpy array and store maximum alloy design
        self.X_enc = np.array(self.X_enc)
        self.max_alloy_design = self.X_enc[list(self.max_Y_index)] #self.X_enc[0]#

        if info:
            print('encoded data:', self.X_enc)
            print('max_alloy_design(s)', self.max_alloy_design)
            print(len(self.X_enc), len(self.X_enc[0]))


    def prep_training(self, val_size=0.2, test_size=0.2, rand1=1193, rand2=1191):
        """
            Prepare training, validation, and test datasets for each target property.

            This function splits the encoded feature data and target values into training,
            validation, and test sets for each objective property, storing them in a structured
            dictionary for later use in machine learning model training.

            Parameters:
            -----------
            val_size : float, optional
                Proportion of data to use for validation set (default: 0.2 or 20%)
            test_size : float, optional
                Proportion of data to use for test set (default: 0.2 or 20%)
            rand1 : int, optional
                Random state seed for first data split (default: 1193)
            rand2 : int, optional
                Random state seed for second data split (default: 1191)

            Returns:
            --------
            None

            Modifies self.dict_sparse_enc_data in-place with prepared datasets

            Notes:
            ------
            - Uses stratified splitting to maintain data distribution across sets
            - Converts numpy arrays to sparse CSC matrices for memory efficiency
            - Stores data for each target property separately in a nested dictionary structure
            - The splitting process:
              1. First splits data into temporary train/validation sets (using rand1)
              2. Then splits temporary train set into final train/test sets (using rand2)
            - All datasets are stored as sparse matrices for efficient memory usage
            - Prints information about dataset sizes for verification

            Algorithm:
            ----------
            1. Initialize empty dictionary for storing prepared data
            2. For each target property:
               - Split data into temporary train/validation sets using rand1
               - Further split temporary train set into final train/test sets using rand2
               - Convert numpy arrays to sparse CSC matrices
               - Store all splits in structured dictionary
               - Print dataset statistics

            Example:
            --------
            For a dataset with 1000 samples and 3 target properties:
            - Creates 3 separate train/validation/test splits
            - Each split contains appropriate proportions of data
            - Stored in self.dict_sparse_enc_data[propertyName][datasetType]
        """

        # Prepare training data for each objective

        print('Prepare training with random numbers:', rand1, rand2)
        self.dict_sparse_enc_data = {}

        # Process each target property separately
        for i, tp in enumerate(self.target_property):
            self.dict_sparse_enc_data[tp] = {}

            # Split data for validation and testing
            # First split: separate validation set
            X_temp, X_val, y_temp, y_val = train_test_split(self.X_enc, self.Y.T[i], test_size=val_size, random_state=rand1)

            # Second split: separate test set from remaining training data
            X_train, X_test, y_train, y_test = train_test_split(X_temp, y_temp, test_size=test_size, random_state=rand2)

            print ('objective:', tp, len(X_train), len(y_train), len(X_val), len(y_val), len(X_test), len(y_test))

            # Store sparse matrices for memory efficiency
            self.dict_sparse_enc_data[tp]['X_test_s'] = sp.sparse.csc_matrix(X_test)
            self.dict_sparse_enc_data[tp]['X_val_s'] = sp.sparse.csc_matrix(X_val)
            self.dict_sparse_enc_data[tp]['X_train_s'] = sp.sparse.csc_matrix(X_train)
            self.dict_sparse_enc_data[tp]['y_test'] = y_test
            self.dict_sparse_enc_data[tp]['y_train'] = y_train
            self.dict_sparse_enc_data[tp]['y_val'] = y_val


    def train_fm(self,  tp='', n_iter=0, init_stdev=0.1, rank=3, l2_reg_w=0.1, l2_reg_V=0.5, search_tpoint = False):
        """
            Train Factorization Machine model with specified parameters and evaluate performance.

            This function trains a Factorization Machine regression model using the
            fastFM library https://arxiv.org/pdf/1505.00641
            and evaluates its performance on training, validation, and test sets.

            Parameters:
            -----------
            tp : str, optional
                Target property name (default: '')
            n_iter : int, optional
                Number of iterations for training (default: 0)
            init_stdev : float, optional
                Initialization standard deviation for FM parameters (default: 0.1)
            rank : int, optional
                Factorization rank (default: 3)
            l2_reg_w : float, optional
                L2 regularization for weight parameters (default: 0.1)
            l2_reg_V : float, optional
                L2 regularization for factor vectors (default: 0.5)
            search_tpoint : bool, optional
                Whether to search for optimal iteration count (default: False)

            Returns:
            --------
            int or None
                If search_tpoint=True: returns optimal iteration count
                If search_tpoint=False: returns 0 (success indicator)

            Notes:
            ------
            - Uses fastFM library for Factorization Machine implementation
            - Supports both fixed iteration training and optimal iteration search
            - Calculates RMSE and R² scores for all datasets
            - Implements early stopping based on validation error turning point
            - Stores trained models and performance metrics in instance variables
            - Requires self.dict_sparse_enc_data to be populated with training data

            Algorithm:
            ----------
            Search Mode (search_tpoint=True):
            1. Initialize FM model with zero iterations
            2. Incrementally train model and track validation error
            3. Detect turning point in validation error (early stopping)
            4. Return optimal iteration count

            Training Mode (search_tpoint=False):
            1. Train FM model with specified parameters
            2. Calculate performance metrics on all datasets
            3. Store trained model and scores
            4. Return success indicator

            """

        if tp == '':
            print('Training preparation error, no target property specified.')
            return 0

        print(tp, '- start training preparation for target property')

        if not search_tpoint:
            # Fixed iteration training
            fm = als.FMRegression(n_iter=n_iter, init_stdev=init_stdev, rank=rank, l2_reg_w=l2_reg_w,
                                      l2_reg_V=l2_reg_V)
            fm.fit(self.dict_sparse_enc_data[tp]['X_train_s'], self.dict_sparse_enc_data[tp]['y_train'])

            print(tp, '- number of iterations to train the FM:')
            print(tp, '- n_iter', n_iter)
            print(tp, '- parameterization of the FM training:')
            print(tp, '- n_iter, init_stdev, rank, l2_reg_w, l2_reg_V:',  n_iter, init_stdev, rank, l2_reg_w, l2_reg_V)

            self.dict_fm[tp] = fm

            # Calculate performance metrics
            self.r2_score_train = r2_score(y_pred=fm.predict(self.dict_sparse_enc_data[tp]['X_train_s']),
                                           y_true=self.dict_sparse_enc_data[tp]['y_train'])
            self.r2_score_val = r2_score(y_pred=fm.predict(self.dict_sparse_enc_data[tp]['X_val_s']),
                                         y_true=self.dict_sparse_enc_data[tp]['y_val'])
            self.r2_score_test = r2_score(y_pred=fm.predict(self.dict_sparse_enc_data[tp]['X_test_s']),
                                         y_true=self.dict_sparse_enc_data[tp]['y_test'])

            print(tp, '>> r2 score on training data:', self.r2_score_train)
            print(tp, '>> r2 score on validation data:', self.r2_score_val)
            print(tp, '>> r2 score on test data:', self.r2_score_test)

            return 0

        else:
            # Iteration search mode
            fm = als.FMRegression(n_iter=0, init_stdev=init_stdev, rank=rank, l2_reg_w=l2_reg_w,
                                      l2_reg_V=l2_reg_V)
            fm.fit(self.dict_sparse_enc_data[tp]['X_train_s'], self.dict_sparse_enc_data[tp]['y_train'])

            # Track performance metrics
            rmse_train = []
            rmse_val = []
            rmse_test =[]
            r2_score_train = []
            r2_score_val = []

            n_iter_max = n_iter
            step_size = 1

            rmse_val_turning_point_index = 0
            first = True

            # Incremental training and performance tracking
            for i in range(1, n_iter_max+1):
                fm.fit(self.dict_sparse_enc_data[tp]['X_train_s'], self.dict_sparse_enc_data[tp]['y_train'], n_more_iter=step_size)
                y_pred_train = fm.predict(self.dict_sparse_enc_data[tp]['X_train_s'])
                y_pred_val = fm.predict(self.dict_sparse_enc_data[tp]['X_val_s'])
                y_pred_test = fm.predict(self.dict_sparse_enc_data[tp]['X_test_s'])

                # Calculate metrics
                rmse_train.append(np.sqrt(mean_squared_error(y_pred=y_pred_train, y_true=self.dict_sparse_enc_data[tp]['y_train'])))
                rmse_val.append(np.sqrt(mean_squared_error(y_pred=y_pred_val, y_true=self.dict_sparse_enc_data[tp]['y_val'])))
                rmse_test.append(np.sqrt(mean_squared_error(y_pred=y_pred_test, y_true=self.dict_sparse_enc_data[tp]['y_test'])))

                # Detect turning point in validation error (early stopping)
                if i > 10:
                    if rmse_val[i-1] > rmse_val[i-2] and first == True:
                        rmse_val_turning_point_index = i-2
                        first = False

            print(tp, '- rmse_val turning point:', rmse_val_turning_point_index, '(should be < or = index of global Min.', np.argmin(rmse_val), ') with value:',
              rmse_val[rmse_val_turning_point_index])
            print(tp, '- training error minimum point index:',np.argmin(rmse_train), 'with value', np.min(rmse_train))
            index_rmse_val_min = np.argmin(rmse_val)
            print(tp, '- validation error minimum point index:',index_rmse_val_min, 'with value', np.min(rmse_val))
            print(tp, '- training error @ minimum point index (val):', index_rmse_val_min, 'with value', rmse_train[index_rmse_val_min])
            print(tp, '- test error @ minimum point index (val):', index_rmse_val_min, 'with value', rmse_test[index_rmse_val_min])

            # Return optimal iteration count (either turning point or global minimum)
            return index_rmse_val_min  # rmse_val_turning_point_index


    def generate_qubo_w_const(self):
        """
            Generate QUBO (Quadratic Unconstrained Binary Optimization) model with constraints
            from Factorization Machine models and encoding requirements.

            This function constructs a comprehensive QUBO model that combines:
            1. Physical objectives from Factorization Machine predictions
            2. Constraint terms for binary encoding requirements
            3. Proper scaling and penalty factor application

            Parameters:
            -----------
            None
                Uses instance variables and methods from the class

            Returns:
            --------
            dict
                Empty dictionary (placeholder return value)

            Notes:
            ------
            - Combines multiple target properties with weighted objectives
            - Incorporates one-hot encoding constraints for binary representation
            - Adds 100% sum constraint for composition validity
            - Applies proper scaling and penalty factors for constraint enforcement
            - Converts to DWave dimod format for quantum optimization
            - Supports both standard and CGFM coordinate systems

            Algorithm:
            ----------
            1. Calculate maximum QUBO matrix values for each target property (for normalization)
            2. Construct combined quadratic matrix from FM factor vectors
            3. Build linear vector from FM weight parameters
            4. Calculate scalar offset from FM intercept terms
            5. Rescale physical QUBO components
            6. Add constraint terms for one-hot encoding and sum constraints
            7. Apply penalty factors to constraints
            8. Final rescaling of complete QUBO matrix
            9. Convert to sparse format and DWave dimod format
            10. Store results for quantum optimization

            Example:
            --------
            For a 12-element alloy with 8-bit encoding:
            - Combines 3 target properties (TC, RHO, YOUNG) with weights
            - Enforces one-hot encoding constraints (each element has at most one active bit)
            - Enforces 100% sum constraint (all compositions sum to 100%)
            - Generates QUBO model ready for quantum annealing

            Warning:
            --------
            - Requires self.dict_fm to contain trained Factorization Machine models
            - Requires self.dict_tp_weights for objective weighting
            - Requires self.penalties for constraint penalty factors
            - Modifies self.V_ij_s, self.bqm, and other instance variables in-place
            - Assumes binary encoding with one-hot constraints
            - Uses sparse matrix representation for memory efficiency
            """

        N_elem = self.N_elem
        N_bits = self.N_bits

        print('shape of V:',self.dict_fm[self.target_property[0]].V_.shape)


        # determine maximum values in the quadratic and linear parts belonging to each target property for
        # QUBO normalization
        self.dict_max_Qij_tp = {tp: 0.0 for tp in self.target_property}

        # Calculate maximum values for each target property to enable proper normalization
        for tp in self.target_property:
           mat = np.matmul(self.dict_fm[tp].V_.T, self.dict_fm[tp].V_)
           print('pre:',np.max([np.max(np.abs(mat)), np.max(np.abs(self.dict_fm[tp].w_))]))

           # Zero out lower triangular matrix (only upper triangular needed)
           for i in range(len(mat)):
               for j in range(len(mat[i])):
                   if not i < j:
                       mat[i][j] = 0.0
           print('post:', np.max([np.max(np.abs(mat)), np.max(np.abs(self.dict_fm[tp].w_))]))
           self.dict_max_Qij_tp[tp] = np.max([np.max(np.abs(mat)), np.max(np.abs(self.dict_fm[tp].w_))])
           print('Maximum values in the QUBO matrix before gauging:', tp, self.dict_max_Qij_tp[tp])

        #  The different max-values provide a mean to balance the influence of the relevant QUBO components of the
        #  different tp.

        # In MO cases with standard weighted-sum scalarization (i.e., w/o the DDTS ansatz) the qubo adds up all
        # target property components multiplied by a defined Pareto weight and the right +/-1 prefactor chosen
        # when a minimum or maximum value is searched (prefactor = -1 in case of maximization problems).

        # Initialize quadratic matrix for combined objectives
        V_ij = np.zeros((self.N_elem * self.N_bits, self.N_elem * self.N_bits))
        print('do rescaling of all TP\'s QUBO matrix elements.')
        print('Use TP weights dict:', self.dict_tp_weights)

        # Combine QUBO components from all target properties with proper weighting
        for tp in self.target_property:
            prefactor_min_max = (-1.0)**int(self.dict_opt_type[tp] == 'max')
            mat = np.matmul(self.dict_fm[tp].V_.T, self.dict_fm[tp].V_)
            V_ij += prefactor_min_max * self.dict_tp_weights[tp] * mat / self.dict_max_Qij_tp[tp]

        # Zero out lower triangular matrix (only upper triangular needed)
        for i in range(N_elem * N_bits):
            for j in range(N_elem * N_bits):
                if not i<j:
                    V_ij[i][j] = 0.0


        # initializing the linear part ---
        # pre factor -1 for max problems
        w_ = np.zeros(self.N_elem * self.N_bits)

        # Build linear vector from all target properties
        for tp in self.target_property:
            prefactor_min_max = (-1.0) ** int(self.dict_opt_type[tp] == 'max')
            w_ += prefactor_min_max * self.dict_tp_weights[tp] * self.dict_fm[tp].w_ / self.dict_max_Qij_tp[tp]

        # initializing the scalar part ---
        # pre factor -1 for max problems
        w0_ = 0.0

        # Build scalar offset from all target properties
        for tp in self.target_property:
            prefactor_min_max = (-1.0) ** int(self.dict_opt_type[tp] == 'max')
            w0_ += prefactor_min_max * self.dict_tp_weights[tp] * self.dict_fm[tp].w0_  / self.dict_max_Qij_tp[tp] # gauging is actually not needed here

        # rescale the merged physical part QUBO:
        print('Rescale the merged physical part QUBO:')
        V_ij, w_, w0_ = rescale_qubo_mat(V_ij, w_, w0_)

        # copy the physical qubo part for later testing (w/o the variable modeling constraints)
        self.V_ij_copy = np.copy(V_ij)
        self.w_copy = np.copy(w_)
        self.w0_copy = w0_

        # Estimate penalty weights based on QUBO matrix elements
        ps_rec = estimate_minimum_penalty_weights(self)
        print('estimated penalty based on QUBO matrix elements:', ps_rec)


####################################################################################################################################
        # Adding constraints to the linear and quadratic terms ---
####################################################################################################################################

        # The implemented constraints rest on a 0-1 encoding model of the design space.
        # Here: Utilization of one-hot encoding including the zero-vector

        # array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]) gives 0 * delta = 0.0
        # array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]) gives 1 * delta = 1 / N_bits
        # array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0]) gives 2 * delta = 2 / N_bits
        # array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1]) gives N_bits * delta = 1.0

        delta_conc = 1./N_bits
        # add the constraints arising due to the encoding ---
        # two penalty terms:
        # I) for each element, bit sum <= 1, and        >> F (one-hotness)
        # II) over all elements value sum must be 1.0   >> G (100 % constraint)

        # Constraint G: 100% sum constraint
        self.G_scal = 1.0
        self.G_lin  = np.array([-2.0 * delta_conc * (j + 1) for i in range(N_elem) for j in range(N_bits)])
        self.G_quad = np.array([[(delta_conc * (j1 + 1)) * (delta_conc * (j2 + 1))
                        for i2 in range(N_elem) for j2 in range(N_bits)]
                       for i1 in range(N_elem) for j1 in range(N_bits)])

        # Adjust diagonal elements
        self.G_lin += np.array([ self.G_quad[k][k] for k in range(len(self.G_quad[0]))])

        # Zero out lower triangular matrix
        for i in range(N_elem * N_bits):
            for j in range(N_elem * N_bits):
                if not i<j:
                    self.G_quad[i][j] = 0.0
        self.G_quad *= 2.0

        # Constraint F: One-hot encoding constraint
        self.F_lin = np.array([-1.0 for i in range(N_elem) for j in range(N_bits)])
        self.F_quad = np.array([[0.0
                        for i2 in range(N_elem) for j2 in range(N_bits)]
                       for i1 in range(N_elem) for j1 in range(N_bits)])

        # Set up quadratic terms for one-hot constraint
        for i2 in range(N_elem):
            for j2 in range(N_bits):
                for i1 in range(N_elem):
                    for j1 in range(N_bits):
                        if i1 == i2:
                            self.F_quad[i2 * N_bits + j2][i1 * N_bits + j1] += 1.0

        # Adjust diagonal elements
        self.F_lin += np.array([ self.F_quad[k][k] for k in range(len(self.F_quad[0]))])

        # Zero out lower triangular matrix
        for i in range(N_elem * N_bits):
            for j in range(N_elem * N_bits):
                if not i < j:
                    self.F_quad[i][j] = 0.0
        self.F_quad *= 2.0

        # Rescale constraint terms individually
        print('Rescale constraint terms of different type individually:')
        self.F_quad, self.F_lin, temp = rescale_qubo_mat(self.F_quad, self.F_lin, 0.0)
        self.G_quad, self.G_lin, self.G_scal = rescale_qubo_mat(self.G_quad, self.G_lin, self.G_scal)

        # Apply penalty factors to constraints
        penalty_factor_1 = self.penalties[0]           # step 1 feasibility (one-hotness)
        penalty_factor_2 = self.penalties[1]           # step 2 feasibility (in total 100 %)

        if not self.use_CGFM:
            self.ps_F = penalty_factor_1 * ps_rec    # step 1 feasibility (one-hotness)
            self.ps_G = penalty_factor_2 * ps_rec    # step 2 feasibility (in total 100 %)
            print('Adapt penalty: step_1, step_2 (w/ cart)',[self.ps_F, self.ps_G])
        else:
            self.ps_F = penalty_factor_1 * ps_rec    # step 1 feasibility (one-hotness)
            self.ps_G = 0.0                          # step 2 feasibility (in total 100 %)
            print('Adapt penalty ps_F, ps_G (w/ CGFM):',[self.ps_F, self.ps_G])

        # Add constraint terms to the QUBO matrix
        w0_  += self.ps_G * np.copy(self.G_scal)
        w_[:self.N_bits*self.N_elem]   += self.ps_G * np.copy(self.G_lin)
        V_ij[:self.N_bits*self.N_elem, :self.N_bits*self.N_elem] += self.ps_G * np.copy(self.G_quad)

        w_[:self.N_bits*self.N_elem]   += self.ps_F * np.copy(self.F_lin)
        V_ij[:self.N_bits*self.N_elem, :self.N_bits*self.N_elem] += self.ps_F * np.copy(self.F_quad)

        # Final rescaling of the complete QUBO matrix with constraints
        print('Final rescaling of the qubo matrix with constraints:')
        V_ij, w_, w0_, self.final_QUBO_scaling_factor = rescale_qubo_mat(V_ij, w_, w0_, return_scaling=True)


        # get non-zero elements from V using sparse format:
        self.V_ij_s = sp.sparse.csc_matrix(V_ij)
        rows, cols = self.V_ij_s.nonzero()
        vals = np.array( [self.V_ij_s[i,j] for i, j in zip(*self.V_ij_s.nonzero())] )
        print(len(rows), len(cols), len(vals))

        ####################################################################################################################################
        # Merging all qubo components and translating to dwave dimod standard form ---
        ####################################################################################################################################

        # Convert to DWave dimod format for quantum optimization
        wi = np.array(w_)

        row_indexes = np.array(rows)
        column_indexes = np.array(cols)
        values = vals
        self.bij = (row_indexes, column_indexes, values)

        w0 = w0_

        # Create Binary Quadratic Model for DWave
        self.bqm = dimod.BinaryQuadraticModel.from_numpy_vectors(linear=wi,
                                                            quadratic=self.bij,
                                                            offset=w0,
                                                            vartype='BINARY')

        # for external use and testing
        self.w = np.copy(w_)
        self.w0 = w0_
        self.V_ij = np.copy(V_ij)

        return {}
