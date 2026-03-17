import numpy as np
import os


def build_directory(folder):
    try:
        os.makedirs(folder)
    except OSError:
        print('Cannot create output directory: ', folder)
        if os.path.isdir(folder):
            print('>> Instead using existing directory: ', folder)


def iterative_hill(v, param, acc=10**-3):
    """
    Perform iterative Hill's method to calculate effective properties from volume fractions.

    This function implements the iterative Hill's method for calculating effective
    material properties based on volume fractions and constituent properties.

    Parameters:
    -----------
    v : array-like
        Volume fraction array, e.g., [0.2, 0.1, 0.7] representing fractions of components
    param : array-like
        Parameter values related to the different fractions (e.g., elastic moduli, thermal conductivities)
    acc : float, optional
        Convergence accuracy threshold (default: 1e-3)

    Returns:
    --------
    tuple
        - e_h: Effective property value calculated using iterative method
        - c: Number of iterations performed until convergence

    Notes:
    ------
    - Implements the iterative Hill's method for effective property calculations
    - Uses both Voigt (upper bound) and Reuss (lower bound) estimates as starting points
    - Iteratively refines the estimate until convergence criterion is met
    - The method alternates between arithmetic and harmonic mean calculations
    - Convergence is based on the difference between effective property and its reciprocal

    Algorithm:
    ----------
    1. Calculate Voigt estimate (weighted arithmetic mean): e_v = Σ(v_i * param_i)
    2. Calculate Reuss estimate (weighted harmonic mean): e_r = 1 / Σ(v_i / param_i)
    3. Initialize with arithmetic mean of estimates: e_h = (e_v + e_r) / 2
    4. Initialize with harmonic mean of reciprocals: s_h = (e_v^-1 + e_r^-1) / 2
    5. Iterate until convergence: e_h = (e_temp + s_temp^-1) / 2, s_h = (e_temp^-1 + s_temp) / 2
    6. Return final effective property and iteration count

    Warning:
    --------
    The function assumes that param values are positive and v values sum to 1.0
    """

    e_v = np.matmul(v, np.array(param).T)
    e_r = 1. / np.matmul(v, 1./np.array(param).T)

    # 1st iteration:
    e_h = (e_v + e_r) / 2.
    s_h = (e_v**-1 + e_r**-1) / 2.
    c = 0
    while (abs(e_h - 1./s_h) > acc):
        c+=1
        # do until convergence:
        e_temp,s_temp = e_h,s_h
        e_h = (e_temp + s_temp**-1) / 2.
        s_h = (e_temp**-1 + s_temp) / 2.
    return e_h, c


def fom_Al_Si_Mg2Si_Al3Ni_Al2Cu(design, to_calc, data_columns=[0,1,2,3]):
    """
        Calculate material properties for Al-based multiphase alloys using various homogenization models.

        This function computes material properties (thermal conductivity, density, Young's modulus,
        solidification interval, and thermal expansion) for aluminum-based multiphase alloys
        based on volume fractions of constituent phases.

        Parameters:
        -----------
        design : array-like
            Volume fraction design vector (percentages) for the alloy phases
        to_calc : list
            List of properties to calculate (e.g., ['TC', 'RHO', 'YOUNG', 'D_SOLID', 'ALPHA'])
        data_columns : list, optional
            Phase indices to include in calculation (default: [0,1,2,3])

        Returns:
        --------
        list
            Calculated material properties in the order specified by to_calc

        Notes:
        ------
        - Assumes 80% aluminum matrix with fixed properties
        - Optimizes 20% fraction among 4 additional phases (Si, Mg2Si, Al3Ni, Al2Cu)
        - Uses different homogenization models for different properties:
          * Mori-Tanaka for thermal conductivity
          * Voigt for density
          * Hill iterative method for Young's modulus
          * Linear fit for solidification interval
          * Turner model for thermal expansion
        - All properties are calculated relative to the aluminum matrix (80% fraction)

        Units:
        ------
        - Elastic moduli: GPa
        - Density: g/cm³
        - Thermal conductivity: W/mK
        - Thermal expansion: ppm/K

        Model assumptions:
        - 80 % matrix Aluminum is fixed by setting parameter matrix_fraction = 0.8
        - remaining 10 % spherical inclusions are optimized
        - the fractional parts of 3 additional phases are modified
        - optimization takes place only with regard to the inclusion phases
        - therefore, a 50 % fraction of phase I means an overall 10 % fraction in the final multiphase alloy

        Algorithm:
        ----------
        1. Scale design fractions to account for 80% matrix fraction
        2. Define material properties for all phases (Si, Mg2Si, Al3Ni, Al2Cu)
        3. Define aluminum matrix properties
        4. Process each requested property:
           - TC: Mori-Tanaka homogenization
           - RHO: Voigt rule (weighted average)
           - YOUNG: Hill iterative method
           - D_SOLID: Linear interpolation based on Si fraction
           - ALPHA: Turner model for thermal expansion
        5. Return calculated properties in requested order

        Example:
        --------
        fom_Al_Si_Mg2Si_Al3Ni_Al2Cu(design=[20, 10, 15, 55], to_calc=['TC', 'RHO'], data_columns=[0,1,2,3])
        Calculates thermal conductivity and density for given composition

        Warning:
        --------
        - Requires iterative_hill function to be defined
        - Assumes data_columns indices correspond to [Si, Mg2Si, Al3Ni, Al2Cu]
        - Properties are calculated relative to 80% aluminum matrix
        """


    matrix_fraction = 0.8

    # Normalize design fractions to account for matrix fraction
    b = np.array([float(i) for i in design]) / 100.
    b = b * (1.0 - matrix_fraction) # gauging, e.g., to 20 % overall, since the matrix takes 80 %

    # four phases [Si, Mg2Si, Al3Ni, Al2Cu]:
    tc_i            = np.array([15.,  11.,  104., 120.])[data_columns]
    rho_i           = np.array([2.3, 2.0, 4.0, 4.4])[data_columns]
    y_modulus_i     = np.array([163.,  116.,  140., 105.])[data_columns]
    b_modulus_i     = np.array([97., 59., 110., 97.])[data_columns]
    alpha_i         = np.array([2.6, 7.5, 13., 17.])[data_columns]

    # aluminium matrix:
    k_matrix = 164.
    rho_matrix = 2.7
    y_modulus_matrix = 70.0
    b_modulus_matrix = 70.0
    alpha_matrix = 23.6

    # target value of linear thermal expansion
    alpha_target = 20.

    # Set default calculation list if none provided
    if to_calc == []:
        to_calc = ['TC', 'RHO', 'YOUNG', 'D_SOLID', 'ALPHA']

    out = []

    # Calculate each requested property
    for obj in to_calc:
        if obj == 'TC':
            # following Mori-Tanaka:
            Q = np.matmul(b, [(k_j - k_matrix) / (2.0 * k_matrix + k_j) for k_j in tc_i ])
            TC = k_matrix * (1.0 + 2.0 * Q) / (1.0 - Q)
            out.append(TC)

        if obj == 'RHO':
            # following "Vogt":
            b_all = np.concatenate(([matrix_fraction], b))  # add the matrix at index 0
            param_all = np.concatenate(([rho_matrix], rho_i))  # add the matrix value at index 0
            rho = np.matmul(b_all, param_all.T)
            out.append(rho)

        if obj == 'YOUNG':
            # following Hill iterative:
            b_all = np.concatenate(([matrix_fraction], b))  # add the matrix at index 0
            param_all = np.concatenate(([y_modulus_matrix], y_modulus_i))  # add the matrix value at index 0
            module = iterative_hill(v=b_all, param=param_all, acc=10 ** -3)[0]
            out.append(module)

        if obj == 'D_SOLID':
            # following simple linear fit, depending only on Si fraction:
            # gives the solidification interval in °C:
            if b[0] < 0.128:
                sol = 75.0 * 0.128 / (0.128 - 0.016) - 75.0 / (0.128 - 0.016) * b[0]
            if b[0] >= 0.128:
                sol = - 100.0 / 0.072 * 0.128 + 100.0 / 0.072 * b[0]
            out.append(sol)

        if obj == 'ALPHA':
            # following Turner model:
            b_all = np.concatenate(([matrix_fraction], b))  # add the matrix at index 0
            alpha_all = np.concatenate(([alpha_matrix], alpha_i))  # add the matrix value at index 0
            bulk_modulus_all = np.concatenate(([b_modulus_matrix], b_modulus_i))

            # Calculate weighted average thermal expansion using bulk modulus weighting
            alpha = np.matmul(b_all, (alpha_all * bulk_modulus_all).T) / np.matmul(b_all, bulk_modulus_all.T)
            alpha = abs(alpha-alpha_target)
            out.append(alpha)

    return out


def create_initial_dataset_biased(data_columns=[0,1,2,3], n_data = 10, file_path=''):
    """
        This function generates a dataset of random compositions for multiphase materials
        and calculates their corresponding material properties using predefined functions.

        Important:
        The applied algorithm is biased with a trend to generate alloy designs with individual large fractions!
        (see for comparison the algorithm in create_initial_dataset_balanced)

        Parameters:
        -----------
        data_columns : list, optional
            List of phase indices to include in the dataset (default: [0,1,2,3])
        n_data : int, optional
            Number of random compositions to generate (default: 10)
        file_path : str, optional
            Path to output CSV file where dataset will be saved (default: '')

        Notes:
        ------
        - Generates random compositions that sum to 100% across specified phases
        - Uses predefined phase names: Si, Mg2Si, Al3Ni, Al2Cu
        - Calculates material properties using fom_Al_Si_Mg2Si_Al3Ni_Al2Cu function
        - Writes results to CSV format with headers including composition and properties
        - Each composition is constrained to sum to exactly 100%

        Algorithm:
        ----------
        1. Define phase names mapping indices to phase labels
        2. Open output file for writing
        3. Write header row with phase names and property columns
        4. For each data point:
           - Generate random permutation of phase indices
           - Assign random concentrations ensuring they sum to 100%
           - Calculate material properties using fom_Al_Si_Mg2Si_Al3Ni_Al2Cu
           - Write row to CSV file
        5. Return empty dictionary

        Example:
        --------
        create_initial_dataset_biased(data_columns=[0,1,2], n_data=5, file_path='dataset.csv')
        Creates 5 random compositions of Si, Mg2Si, and Al3Ni phases
    """

    phases = {0: 'Si', 1: 'Mg2Si', 2: 'Al3Ni', 3: 'Al2Cu'}
    n_el = len(data_columns)
    input_file = open(file_path, 'w')
    input_file.write(','.join([phases[i] for i in data_columns]) + ',TC,RHO,YOUNG,D_SOLID,ALPHA\n')
    for d_i in range(n_data):
        concentrations = np.zeros(n_el)
        el_ind = np.arange(n_el)
        np.random.shuffle(el_ind)
        for c_i in el_ind[0:-1]:
            concentrations[c_i] = np.random.random()*(100.-np.sum(concentrations))
        concentrations[el_ind[-1]] = 100.0 - np.sum(concentrations)

        tp_list = fom_Al_Si_Mg2Si_Al3Ni_Al2Cu(data_columns=data_columns, design=concentrations, to_calc=[])
        line = ','.join(['%.9f' % c_i for c_i in concentrations]) + ',' + ','.join(['%.9f' % tp for tp in tp_list]) + '\n'
        input_file.write(line)

    input_file.close()
    return {}


def create_initial_dataset_balanced(data_columns=[0,1,2,3], n_data = 10, file_path=''):
    """
        This function generates a dataset of random compositions for multiphase materials
        and calculates their corresponding material properties using predefined functions.

        Important: The applied algorithm generates alloy designs with balanced fractions
        (in contrast with create_initial_dataset_biased)

        Parameters:
        -----------
        data_columns : list, optional
            List of phase indices to include in the dataset (default: [0,1,2,3])
        n_data : int, optional
            Number of random compositions to generate (default: 10)
        file_path : str, optional
            Path to output CSV file where dataset will be saved (default: '')

        Notes:
        ------
        - Generates random compositions that sum to 100% across specified phases
        - Uses predefined phase names: Si, Mg2Si, Al3Ni, Al2Cu
        - Calculates material properties using fom_Al_Si_Mg2Si_Al3Ni_Al2Cu function
        - Writes results to CSV format with headers including composition and properties
        - Each composition is constrained to sum to exactly 100%

        Algorithm:
        ----------
        1. Define phase names mapping indices to phase labels
        2. Open output file for writing
        3. Write header row with phase names and property columns
        4. For each data point:
           - Generate random permutation of phase indices
           - Assign random concentrations ensuring they sum to 100%
           - Calculate material properties using fom_Al_Si_Mg2Si_Al3Ni_Al2Cu
           - Write row to CSV file
        5. Return empty dictionary

        Example:
        --------
        create_initial_dataset_balanced(data_columns=[0,1,2], n_data=5, file_path='dataset.csv')
        Creates 5 random compositions of Si, Mg2Si, and Al3Ni phases
    """

    phases = {0: 'Si', 1: 'Mg2Si', 2: 'Al3Ni', 3: 'Al2Cu'}
    input_file = open(file_path, 'w')
    input_file.write(','.join([phases[i] for i in data_columns]) + ',TC,RHO,YOUNG,D_SOLID,ALPHA\n')
    N_columns = len(data_columns)
    for d_i in range(n_data):
        concentrations = np.zeros(N_columns)
        num_ticks = N_columns + 1
        pos_ticks = np.zeros(num_ticks)
        pos_ticks[1:-1] = np.random.random(num_ticks-2) * 100.
        pos_ticks[-1] = 100.
        pos_ticks = np.sort(pos_ticks)
        for c_i in range(N_columns):
            concentrations[c_i] = pos_ticks[c_i+1] - pos_ticks[c_i]
        np.random.shuffle(concentrations)

        tp_list = fom_Al_Si_Mg2Si_Al3Ni_Al2Cu(data_columns=data_columns, design=concentrations, to_calc=[]) # fom_material(data_columns, concentrations, to_calc=[], mode='ref_Si_te')
        line = ','.join(['%.9f' % c_i for c_i in concentrations]) + ',' + ','.join(['%.9f' % tp for tp in tp_list]) + '\n'
        input_file.write(line)

    input_file.close()
    return {}

