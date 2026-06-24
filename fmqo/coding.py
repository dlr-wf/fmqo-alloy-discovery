import numpy as np


class coding_env:
    """
        Coordinate transformation environment required for the Constraint Guided Feature Mapping (CGFM) ansatz.
        In particular, to transform Cartesian to the CGFM (here polar) coordinate system and vice versa.

        This class manages the CGFM mapping between, which is here implemented to treat the systematic
        constraints of the multiphase alloy design optimization. It supports both fixed and shuffled
        coordinate assignments.

        Attributes:
        -----------
        N_CGFM_coord : int
            Number of CGFM coordinates
        shuffled_assignment : list
            Current assignment of CGFM coordinate indices
        shuffled_assignment_cart : list
            Current assignment of Cartesian coordinate indices

        Notes:
        ------
        - Designed for N-dimensional coordinate transformations
        - Supports both CGFM and Cartesian coordinate systems
        - Allows coordinate shuffling for different geometric mappings
        - Used primarily in CGFM (Canonical Geometric Framework Method) applications
        - Coordinate assignments can be fixed or randomized for different transformations

        Example:
        --------
        For a 3-element system (N_CGFM_coord=3):
        - CGFM coordinates: 3 angles
        - Cartesian coordinates: 4 values (including homogeneous coordinate)
        - Supports transformations between these representations
        """

    def __init__(self, N_CGFM_coord):
        """
        Initialize coordinate environment with specified number of CGFM (here polar) coordinates.

        Parameters:
        -----------
        N_CGFM_coord : int
            Number of CGFM coordinates to initialize (typically number of elements)
        """
        self.N_CGFM_coord = N_CGFM_coord
        self.shuffled_assignment = []
        self.shuffled_assignment_cart = []

        # Initialize default coordinate assignments
        self.set_CGFM_coord_assignment(assignment=np.array([i for i in range(self.N_CGFM_coord)]))
        self.set_cart_coord_assignment(assignment=np.array([i for i in range(self.N_CGFM_coord+1)]))

    def set_CGFM_coord_assignment(self, assignment):
        """
        Set the assignment of CGFM (here polar) coordinate indices.

        Parameters:
        -----------
        assignment : array-like
            Array specifying the mapping of CGFM coordinates

        Returns:
        --------
        int or array-like
            Returns 0 on success, or assignment array on error

        Notes:
        ------
        - Validates that assignment length matches N_CGFM_coord
        - Sets the shuffled_assignment attribute
        - Prints confirmation of assignment
        """
        if len(assignment) != self.N_CGFM_coord:
            print('Error: Coordinate dimensionality wrong.')
            return assignment
        else:
            self.shuffled_assignment = assignment
            print('CGFM coordinate assignment set to vector:', self.shuffled_assignment)
            return 0

    def set_cart_coord_assignment(self, assignment):
        """
        Set the assignment of Cartesian coordinate indices.

        Parameters:
        -----------
        assignment : array-like
            Array specifying the mapping of Cartesian coordinates

        Returns:
        --------
        int or array-like
            Returns 0 on success, or assignment array on error

        Notes:
        ------
        - Validates that assignment length matches N_CGFM_coord + 1
        - Sets the shuffled_assignment_cart attribute
        - Prints confirmation of assignment
        """
        if len(assignment) != self.N_CGFM_coord + 1:
            print('Error: Coordinate dimensionality wrong.', len(assignment), 'must be', self.N_CGFM_coord + 1)
            return assignment
        else:
            self.shuffled_assignment_cart = assignment
            print('Cartesian coordinate assignment set to vector:', self.shuffled_assignment_cart)
            return 0

    def shuffle_CGFM_coord(self):
        """Randomly shuffle the CGFM coordinate assignment."""
        np.random.shuffle(self.shuffled_assignment)
        print('CGFM coordinates: Set shuffled assignment vector to:', self.shuffled_assignment)

    def shuffle_cart_coord(self):
        """Randomly shuffle the Cartesian coordinate assignment."""
        np.random.shuffle(self.shuffled_assignment_cart)
        print('Cartesian coordinates: Set shuffled assignment vector to:', self.shuffled_assignment_cart)

    def print(self):
        """Print current coordinate assignments for debugging and verification."""

        print('>> CGFM coordinate assignment vector used:', self.shuffled_assignment)
        print('>> Cartesian coordinate assignment vector used:', self.shuffled_assignment_cart)

    def ratio_to_CGFM(self, x_vec, dim_x=3):
        """
        Convert Cartesian fraction coordinates to CGFM (here polar) coordinates.

        Parameters:
        -----------
        x_vec : array-like
            Input ratio coordinates to convert
        dim_x : int, optional
            Dimension of the coordinate system (default: 3)

        Returns:
        --------
        numpy.ndarray
            Converted CGFM coordinates (angles)

        """

        r = 10.
        x_vec = np.sqrt(x_vec)
        phi = np.zeros((len(x_vec), dim_x-1))
        for i in range(len(x_vec)):
            for j in range(dim_x-1):
                phi[i][self.shuffled_assignment[j]] = np.arctan2(np.sqrt(np.sum(x_vec[i][self.shuffled_assignment_cart[j+1:]] ** 2)), x_vec[i][self.shuffled_assignment_cart[j]])
        return phi


    def CGFM_to_ratio(self, angle_vec, dim_x=3):
        """
        Convert CGFM (here polar) coordinates to ratio coordinates.

        Parameters:
        -----------
        angle_vec : array-like
            Input CGFM coordinates (angles) to convert
        dim_x : int, optional
            Dimension of the coordinate system (default: 3)

        Returns:
        --------
        numpy.ndarray
            Converted ratio coordinates

        """

        r = 10.
        angle_vec = np.array(angle_vec)
        x_vec = np.ones((len(angle_vec), dim_x))
        for i in range(len(x_vec)):
            for j in range(dim_x):
                x_vec[i][j] *= r
                for k in range(j):
                    x_vec[i][self.shuffled_assignment_cart[j]] *= np.sin(angle_vec[i, self.shuffled_assignment[k]])
                if j < dim_x-1:
                    x_vec[i][self.shuffled_assignment_cart[j]] *= np.cos(angle_vec[i, self.shuffled_assignment[j]])
        return x_vec ** 2.


def x_to_1hot_all0(x, N=10, bound=[0., 100.]):
    """
    Convert a continuous value to one-hot (or all-zero) encoded binary representation.

    This function transforms a continuous value into a binary vector where at most
    one bit is set to 1, representing the value within specified bounds using uniform
    quantization.

    Parameters:
    -----------
    x : float
        Continuous value to encode
    N : int, optional
        Number of bits in the binary representation (default: 10)
    bound : list, optional
        Lower and upper bounds [min, max] for the value (default: [0., 100.])

    Returns:
    --------
    numpy.ndarray
        One-hot or all-zero encoded binary vector of length N

    Notes:
    ------
    - Values outside bounds return error and np.inf
    - Special handling for edge cases (0.0 and 100.0)
    - The hot bit represents the quantized value position
    - Half-bin offset ensures proper boundary handling

    Algorithm:
    ----------
    1. Validate that x is within specified bounds
    2. Normalize x to [0, bound[1]-bound[0]]
    3. Calculate bin width (delta)
    4. Apply half-bin offset for better quantization
    5. Determine which bin the value falls into
    6. Set corresponding bit to 1, others to 0

    Examples:
    ---------
    x_to_1hot_all0(100.0, 10, [0,100]) = array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    x_to_1hot_all0(0.0, 10, [0, 100]) = array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    x_to_1hot_all0(4.99, 10, [0, 100]) = array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    x_to_1hot_all0(5.0, 10, [0, 100]) = array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    x_to_1hot_all0(14.99, 10, [0, 100]) = array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    x_to_1hot_all0(15.00, 10, [0, 100]) = array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0])

    Warning:
    --------
    - Returns np.inf if x is outside bounds
    """

    if not bound[0] <= x <= bound[1]:
        print('Error: variable not in bounds with value:', x, 'and bounds:', bound)
        return np.inf

    x_ = x - bound[0]
    delta = (bound[1] - bound[0]) / N
    code = np.zeros(N, dtype=int)
    if x_ < 0.5 * delta:
        return code
    elif x_ == bound[1]:
        code[-1] = 1
        return code
    else:
        x_ = x_ - 0.5 * delta
        x_ /= delta
        hot_bit_index = int(x_)
        code[int(hot_bit_index)] = 1
        return code


def decode_list_1hot_all0_to_x(chr_parts, bit_array_list, boundaries):
    """
    Decode "one-hot or all-zero" encoded binary vectors back to continuous values.

    This function converts binary representations back to continuous values
    using the reverse process of x_to_1hot_all0, reconstructing the original
    continuous values from their binary encodings.

    Parameters:
    -----------
    chr_parts : list
        List of [from_incl, to_incl] ranges for each variable's bit positions
    bit_array_list : list
        List of binary bit arrays to decode
    boundaries : list
        List of [min, max] bounds for each variable

    Returns:
    --------
    numpy.ndarray
        Array of decoded continuous values for each bit array

    Notes:
    ------
    - Reconstructs continuous values from "one-hot or all zero" encoded binary representations
    - Uses the position of the hot bit to determine the value
    - Applies proper scaling based on bit array length and value boundaries
    - Handles edge cases where no bits are set (returns lower bound)
    - Supports multiple variables with different bit lengths and boundaries

    Algorithm:
    ----------
    1. For each bit array in the list:
       a. For each variable's bit range:
          i. Extract the relevant bits
          ii. Calculate coding fidelity (resolution)
          iii. Find the hot bit position
          iv. Calculate continuous value based on hot bit position
       b. Store reconstructed values for the bit array
    2. Return array of all reconstructed values

    Example:
    --------
    For a 3-variable system with 10-bit encoding each:
    - Input:
        bit_array_list = [[0,0,0,0,0,0,0,0,0,0, 1,0,0,0,0,0,0,0,0,0, 0,1,0,0,0,0,0,0,0,0],
                            [0,0,1,0,0,0,0,0,0,0, 0,0,0,1,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,1]]
        chr_parts = [[0,9],[10,19],[20,29]]
    - Output: [[  0.  10.  20.], [ 30.  40. 100.]] (reconstructed continuous values)

    Warning:
    --------
    - This function does not check for "one-hot or all zero" feasibility!
    - Requires chr_parts to match bit_array structure
    - Assumes bit arrays are properly formatted
    - Boundaries must match variable count
    """

    values_f_list = []

    # Process each bit array in the list
    for k, bit_array in enumerate(bit_array_list):
        values_f = []

        # Process each variable's bit range
        for var_i, chr_part in enumerate(chr_parts):
            from_incl = chr_part[0]
            to_incl = chr_part[1] + 1
            sub_bit_number = to_incl - from_incl
            sub_bit_array = bit_array[from_incl:to_incl]
            sub_interval_le = boundaries[var_i][0]
            sub_interval_ue = boundaries[var_i][1]

            range_fitness_value = float(sub_interval_ue) - float(sub_interval_le)
            coding_fidelity = range_fitness_value / sub_bit_number

            # Check if any bits are set
            if '1' in sub_bit_array or 1 in sub_bit_array:
                hot_pos_index_from_l = np.argsort(sub_bit_array)[-1]
                hot_pos_index_from_r = sub_bit_number - 1 - hot_pos_index_from_l

                # Calculate continuous value based on hot bit position
                value_f = sub_interval_le + (hot_pos_index_from_l + 1) * coding_fidelity
            else:
                # No bits set, return lower bound
                value_f = sub_interval_le

            values_f = values_f + [value_f]
        values_f_list += [values_f]
    return np.array(values_f_list)



def x_to_1hot_all0_flex_CGFM_c(x, N=10, bound=[0., 0.5*np.pi]):

    if not bound[0] <= x <= bound[1]:
        print('Error: variable not in bounds with value:', x, 'and bounds:', bound)
        return np.inf

    x_ = (x - bound[0]) / (bound[1] - bound[0])
    #print(x_)
    delta = [np.arccos(np.sqrt(i*1.0/N))  for i in range(N)] #(bound[1] - bound[0]) / N
    delta.reverse()

    # for N=10:
    # delta (reversed) = [0.3217505543966423, 0.46364760900080615, 0.5796397403637042, 0.6847192030022828, 0.7853981633974483,
    #  0.8860771237926137, 0.9911565864311924, 1.1071487177940904, 1.2490457723982544, 1.5707963267948966]
    delta = (0.5 * np.pi)**-1 * np.array(delta)

    code = np.ones(N, dtype=int)
    low_half = 0.5 * delta[0]
    up_half = delta[-2] + 0.5 * (delta[-1] - delta[-2])
    if x_ < low_half:
        code = np.zeros(N, dtype=int)
        return code
    elif up_half <= x_:
        code = np.zeros(N, dtype=int)
        code[-1] = 1
        return code
    else:
        code = np.zeros(N, dtype=int)
        if delta[0] - 0.5 * (delta[0] - 0.0) <= x_ < delta[0] + 0.5 * (delta[1] - delta[0]):
            code[0] = 1
        for i in range(2,N):
            if delta[i-1] - 0.5 * (delta[i-1] - delta[i-2]) <= x_ < delta[i-1] + 0.5 * (delta[i] - delta[i-1]):
                code[i-1] = 1

        return code


def decode_list_1hot_all0_flex_CGFM_c(chr_parts, bit_array_list, boundaries):
    decoded_array_list = []
    N_bits = int(len(bit_array_list[0]) / len(chr_parts))

    values = [np.arccos(np.sqrt(i*1.0/N_bits))  for i in range(N_bits)] #(bound[1] - bound[0]) / N
    values.reverse()
    values = (0.5 * np.pi)**-1 * np.array(values)

    for bit_array in bit_array_list:

        decoded_array = []

        for k, indexpair_from_to in enumerate(chr_parts):
            from_incl = indexpair_from_to[0]
            to_incl = indexpair_from_to[1] + 1
            single_variable_code_str =  np.array(bit_array[from_incl:to_incl])

            if np.sum(single_variable_code_str) < 0.0 or np.sum(single_variable_code_str) > 1.0:
                print("decoding error :: one-hot feasibility")
                return {}

            elif not (1. in single_variable_code_str):
                decoded_array.append(boundaries[k][0])

            else:
                index_of_zero = np.argsort(single_variable_code_str)[-1]
                decoded_array.append(values[index_of_zero] * (boundaries[k][1] - boundaries[k][0]) + boundaries[k][0])

        decoded_array_list.append(decoded_array)
    return  np.array(decoded_array_list)


