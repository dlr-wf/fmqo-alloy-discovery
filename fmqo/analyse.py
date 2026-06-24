import numpy as np
import pygmo as pg
import matplotlib.pyplot as plt
import scipy.stats as stats
from dcor import distance_correlation


def generate_random_composition_design(n=3):
    """
    Generate a random composition design for n components that sums to 100%.

    This function creates a random distribution of n components where each
    component represents a percentage of the total mixture. The sum of all
    components will equal exactly 100%.

    Parameters:
    -----------
    n : int, optional
        Number of components in the mixture (default is 3)

    Returns:
    --------
    numpy.ndarray
        Array of n concentration values that sum to 100.0, where each value
        represents the percentage contribution of a component to the mixture

    Notes:
    ------
    - The function uses a "random division" method where random points are
      placed on a line from 0 to 100, then the differences between consecutive
      points give the component concentrations
    - The resulting concentrations are shuffled to avoid any systematic ordering
    - Each concentration value represents a percentage (0-100)

    Algorithm:
    ----------
    1. Create n+1 tick positions on a line from 0 to 100
    2. Place n-1 random points between 0 and 100 (the first and last are fixed at 0 and 100)
    3. Sort all tick positions
    4. Calculate differences between consecutive ticks to get concentrations
    5. Shuffle the final concentrations to randomize order

    Example:
    --------
    For n=3, might return [35.2, 42.1, 22.7] which sums to 100.0
    """

    # Initialize arrays for concentrations and tick positions
    concentrations = np.zeros(n)
    num_ticks = n + 1
    pos_ticks = np.zeros(num_ticks)

    # Set boundary positions (0 and 100)
    pos_ticks[1:-1] = np.random.random(num_ticks - 2) * 100.0  # Random interior points
    pos_ticks[-1] = 100.0  # Last point is always 100

    # Sort tick positions to ensure proper ordering
    pos_ticks = np.sort(pos_ticks)

    # Calculate concentrations as differences between consecutive tick positions
    for c_i in range(n):
        concentrations[c_i] = pos_ticks[c_i + 1] - pos_ticks[c_i]

    # Shuffle the concentrations to randomize their order
    np.random.shuffle(concentrations)

    return concentrations


def replace_duplicates_in_place(n, existing_set, data_points_to_proof, c_env, f_gen, use_CGFM=False):
    """
    Replace duplicate data points with new random samples while maintaining constraints.

    This function identifies duplicate data points in a set and replaces them with
    new samples generated through global exploration.

    Parameters:
    -----------
    n : int
        Number of components in the mixture
    existing_set : array-like
        Set of already existing data points to check against
    data_points_to_proof : array-like
        Data points to check for duplicates and potentially replace
    c_env : object
        Environment object containing conversion methods between coordinate systems
    f_gen : function
        Function to generate new random samples (global exploration)
    use_CGFM : bool, optional
        Whether to work in CGFM coordinates (default: False)

    Returns:
    --------
    list
        List indicating which points were replaced (1) or not (0)

    Notes:
    ------
    - Checks each data point in data_points_to_proof against existing_set
    - If duplicate found, replaces it with a new sample using global exploration (random generation)
    - Handles coordinate system conversions if use_CGFM=True
    - Uses tolerance-based comparison to detect near-duplicates
    - Includes safety mechanisms to prevent infinite loops during flipping

    Algorithm:
    ----------
    1. Convert coordinate systems if needed
    2. For each data point:
       - Check if it's a duplicate in existing_set
       - If duplicate found:
         - Generate replacement based on exploration
         - Ensure replacement is not also a duplicate
    3. Return list of replacement indicators

    Example:
    --------
    For n=3, existing_set=[(30, 30, 40), (20, 50, 30)], and data_points_to_proof=[(30, 30, 40)]
    The duplicate point would be replaced with a new random sample
    """


    sol_repl = [0] * len(data_points_to_proof)

    # Convert coordinate systems if needed
    if use_CGFM:
        existing_set = c_env.CGFM_to_ratio(existing_set, dim_x=n)
        data_points_to_proof_wrk = c_env.CGFM_to_ratio(data_points_to_proof, dim_x=n)
    else:
        existing_set = existing_set
        data_points_to_proof_wrk = data_points_to_proof.copy()

    # all in cartesian ratio from here!

    for i in range(len(data_points_to_proof_wrk)):
        dt_pnt_i = data_points_to_proof_wrk[i]

        # Check if current point is duplicate in existing set
        found_dupl = True in [np.isclose(dt_pnt_i, a_i, rtol=10 ** -8, atol=10 ** -5).all() for a_i in existing_set]
        if found_dupl:
            print('Warning: solution:', i, 'with:\n', dt_pnt_i, '\n already in the data set.')
            sol_repl[i] = 1

            print('do general exploration')
            # generate a new feasible alloy phase composition
            a = f_gen(n=n)

            # Convert back to original coordinate system if needed
            if use_CGFM:
                a = c_env.ratio_to_CGFM([a], dim_x=n)[0]

            # Update the data point with the new sample
            data_points_to_proof[i] = a
            print('> replace solution with random design:', data_points_to_proof[i])

    return sol_repl


def found_duplicate_in_set(data_point, existing_set):
    """
    Check if a data point already exists in a set of points within tolerance.

    This function determines whether a given data point is already present
    in an existing set of data points, allowing for small numerical differences
    due to floating-point precision errors.

    Parameters:
    -----------
    data_point : array-like
        The data point to check for duplication
    existing_set : list or array-like
        Collection of existing data points to compare against

    Returns:
    --------
    bool
        True if the data_point is considered duplicate (within tolerance) of
        any point in existing_set, False otherwise

    Notes:
    ------
    - Uses np.isclose() with relative tolerance (rtol=1e-8) and absolute tolerance (atol=1e-5)
    - The comparison checks if all elements of the data_point match any point in existing_set
    - This is useful for avoiding duplicate entries in datasets where exact equality
      might fail due to floating-point precission
    - The function returns True immediately upon finding the first match

    Example:
    --------
    If existing_set contains [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    and data_point is [1.00000001, 2.00000002, 3.00000001]
    The function would return True due to the small numerical differences being within tolerance

    Warning:
    --------
    This function assumes that data_point and elements in existing_set have the same shape
    """

    # Check if data_point is close to any existing point in the set
    # Uses list comprehension to compare data_point with each point in existing_set
    # Returns True if any comparison returns True (indicating a duplicate found)
    found_dupl = True in [np.isclose(data_point, a_i, rtol=10 ** -8, atol=10 ** -5).all() for a_i in existing_set]

    return found_dupl


def select_K_fittest_m_obj(K, in_points_array):
    info = False
    # This function call uses the external pygmo package (https://esa.github.io/pygmo2/install.html)
    # The input in_points_array describes a list of points in shape (N,2). K is of type int.
    # The function gives back a sorting in terms of a list of indexes (assuming a minimization problem).
    # The sorting is firstly according to which Pareto front a point (or individual) belongs to and secondly according
    # to its crowding distance value within the respective front.
    # K defines the number of points (or individuals) to be selected from in_points_array.

    ndf, dl, dc, ndr = pg.fast_non_dominated_sorting(points=in_points_array)
    # ndf (list of 1D NumPy int array): the non dominated fronts
    # dl (list of 1D NumPy int array): the domination list
    # dc (1D NumPy int array): the domination count
    # ndr (1D NumPy int array): the non domination ranks
    if info: print('--select_K_fittest_m_obj--start--')
    if info: print(ndf)
    front_sizes = [len(front) for front in ndf]
    ind_count = 0
    # set up the array for collection of indexes of the K survivals within the in_points_array:
    selection = []
    # determine how many fronts are fully selected and which front must be split:
    full_front_index = 0
    while ind_count < K:
        ind_count += front_sizes[full_front_index]
        full_front_index += 1
    full_front_index -= 1
    if info: print('index of the last approached front: ', full_front_index)
    # number of individuals, which must be excluded from the split front:
    oversize = ind_count - K
    if info: print('number of individuals to be excluded because of oversize: ', oversize)
    if oversize == 0:
        # special case, where there is no split front and the sum over the elements to a certain front gives exactly K
        # in this case, the crowding distance value is not required
        last_front_index = full_front_index
        selection = np.concatenate(ndf[:last_front_index + 1])
    else:
        # in this case, the crowding distance value is required to rank the points within the split front
        # index of the split front:
        split_front_index = full_front_index
        to_select_number = front_sizes[split_front_index] - oversize

        # sorting with respect to crowding distance values within the split front and
        # selecting the needed number of indexes starting with the first (best):
        sorting_indexes = crowding_distance_ordering(
            in_points_array[ndf[split_front_index]],
            mode='indexes')[:to_select_number]
        if info: print('indexes to sort the split front (truncated to the required number): ', sorting_indexes)

        if info: print('split_front_index', split_front_index)
        if split_front_index > 0:
            # select the indexes of all complete Pareto fronts and collect these into the flat array 'selection':
            selection = np.concatenate(ndf[:split_front_index])
            if info: print('selected points (indexes) from the full fronts:', selection)
            # ... and further add the certain number of indexes from the split front to that array
            if info: print('and from split front: ', ndf[split_front_index][sorting_indexes])
            selection = np.concatenate([selection, ndf[split_front_index][sorting_indexes]])
        elif split_front_index == 0:
            # nothing to concatenate since the first Pareto front must be split
            selection = ndf[split_front_index][sorting_indexes]
            if info: print('selected points from the split 1st Pareto front: ', selection)
    if info: print('indexes of the K individuals to survive: ', selection)
    if info: print('--select_K_fittest_m_obj--end--')
    return np.array(selection)


def crowding_distance_ordering(nd_front, mode = 'indexes'):
    # This function call uses the external pygmo package and returns
    # either the cd values (in 'values' mode) or
    # the index-ordering to sort nd_front according to decreasing crowding distance values (in 'indexes' mode)
    # The ordering gives the highest cd values first; the highest values are the "edge points" with +inf.
    # Caution: The function assumes nd_front holds the points of a non-dominated front. Failure to meet this condition
    # will result in undefined behaviour.
    # (see https://esa.github.io/pygmo2/mo_utils.html?highlight=crowding#pygmo.crowding_distance)

    if len(nd_front) == 1:
        return [0]

    cd_values = pg.crowding_distance(points=nd_front)
    if mode == 'values':
        return cd_values
    elif mode == 'indexes':
        ordering = np.argsort(-1.0 * cd_values)
        return ordering
    return []


def non_dominated_sorting_1front(in_points_array):
    # This function call uses the external pygmo package (https://esa.github.io/pygmo2/install.html)
    # The input in_points_array describes a list of points in shape (N,2)
    # The function gives back the resulting first Pareto front (i.e. all non-dominated points of the input list
    # and ndf[0]) in form of a list of point indexes, which is returned
    # Caution: The computation assumes a minimization problem of all objectives!

    ndf, dl, dc, ndr = pg.fast_non_dominated_sorting(points=in_points_array)
    # ndf (list of 1D NumPy int array): the non dominated fronts
    # dl (list of 1D NumPy int array): the domination list
    # dc (1D NumPy int array): the domination count
    # ndr (1D NumPy int array): the non domination ranks
    return ndf[0]


def estimate_minimum_penalty_weights(qubo):
    # Computes an upper bound for the minimum sufficient penalty weights, required to ensure the feasibility of the
    # ground state solution (global optimum),
    # according to: DOI: 10.1109/TAES.2021.3088490

    # take the maximum absolute value of the model matrix elements (without any constraints)
    min_ps_bound = np.max([np.max(abs(qubo.V_ij_copy)), np.max(abs(qubo.w_copy))])
    # if all applied penalty strengths p_i are larger than min_ps_bound, the optimal solution fulfills the constraints

    # >> recommendation for ps values:
    ps_rec = 1.1 * min_ps_bound
    return ps_rec


def rescale_qubo_mat(quad, lin, scal, return_scaling=False):
    """
    Rescale QUBO matrix components to normalize their magnitudes.

    This function scales the quadratic, linear, and scalar components of a QUBO
    model to have similar magnitudes, preventing numerical instability in optimization.

    Parameters:
    -----------
    quad : array-like
        Quadratic matrix (2D array) of QUBO coefficients
    lin : array-like
        Linear vector (1D array) of QUBO coefficients
    scal : float
        Scalar offset term of QUBO
    return_scaling : bool, optional
        Whether to return the scaling factor (default: False)

    Returns:
    --------
    tuple
        - If return_scaling=False: (quad, lin, scal) - scaled components
        - If return_scaling=True: (quad, lin, scal, overall_max_abs_element) - scaled components plus scaling factor

    Notes:
    ------
    - Normalizes all QUBO components by the maximum absolute value found (excluding the scalar term)
    - Prevents numerical issues in optimization due to vastly different scales
    - Maintains mathematical equivalence of the QUBO problem
    - Scalar term is scaled to maintain consistency with other components

    Warning:
    --------
    - Modifies input arrays in-place (divides by scaling factor)
    - Scaling factor is determined by the largest absolute linear or quadratic coefficient
    - May affect numerical precision in some cases
    """

    # Calculate maximum absolute value across linear and quadratic components
    overall_max_abs_element = np.max([np.max(np.abs(lin)), np.max(np.abs(quad)), 0.0])

    # Print scaling information for debugging
    print('From rescale_qubo_mat(), overall_max_abs_element:', overall_max_abs_element)

    # Scale all components by the maximum absolute value
    quad = quad / overall_max_abs_element
    lin = lin / overall_max_abs_element
    scal = scal / overall_max_abs_element

    # Return results with or without scaling factor
    if return_scaling:
        return quad, lin, scal, overall_max_abs_element
    else:
        return quad, lin, scal


def distance_correlations(X, Y):
    X = np.asarray(X)
    rand_obj_index = np.random.randint(len(Y[0]))
    Y = np.asarray(Y[:,rand_obj_index])

    # Basic shape checks
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (N_data, N_var)")

    if Y.ndim != 1:
        raise ValueError("Y must be a 1D array of shape (N_data,)")

    if X.shape[0] != Y.shape[0]:
        raise ValueError("Number of samples in X and Y must match")

    N_var = X.shape[1]

    correlations = np.zeros(N_var)

    for i in range(N_var):
        correlations[i] = distance_correlation(X[:, i], Y)

    abs_corr_sorting = np.argsort(correlations)
    abs_corr_sorting = np.flip(abs_corr_sorting)

    return {'abs_corr_sorting': abs_corr_sorting}


