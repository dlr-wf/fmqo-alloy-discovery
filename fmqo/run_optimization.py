import dwave.samplers
import time
import numpy as np


def analyse_bqm_for_beta_minmax(bqm):
    """
        Estimate minimum and maximum beta values for simulated annealing based on BQM.

        This function calculates the appropriate temperature range (beta values) for
        simulated annealing optimization based on the structure of a Binary Quadratic Model (BQM).

        Parameters:
        -----------
        bqm : object
            Binary Quadratic Model containing the optimization problem

        Returns:
        --------
        tuple
            - beta_start: Minimum beta value (maximum temperature) for simulated annealing
            - beta_end: Maximum beta value (minimum temperature) for simulated annealing

        Notes:
        ------
        - Converts the BQM to Ising form to analyze its structure
        - Uses DWave's default beta range calculation based on:
          * Linear coefficients (h) and quadratic interactions (J)
          * Maximum single-qubit excitation rate (0.01)
          * Temperature scaling with system size
        - The beta values define the temperature schedule for simulated annealing
        - Higher beta values correspond to lower temperatures (more selective sampling)

        Algorithm:
        ----------
        1. Convert BQM to Ising formulation (linear terms, quadratic interactions, offset)
        2. Calculate default beta range using DWave's internal algorithm
        3. Return the calculated minimum and maximum beta values

        References:
        -----------
        Implementation based on DWave samplers source code:
        https://github.com/dwavesystems/dwave-samplers/blob/1.2.0/dwave/samplers/sa/sampler.py#L41
    """


    ising_h, ising_J, ising_o = bqm.to_ising()
    beta_start, beta_end = dwave.samplers.sa.sampler._default_ising_beta_range(h=ising_h,
                                                                               J=ising_J,
                                                                               max_single_qubit_excitation_rate=0.01,
                                                                               scale_T_with_N=True)
    return beta_start, beta_end


def run_simulated_annealing(bqm, num_reads, num_sweeps, num_sweeps_per_beta, beta_range_i, beta_range_f,
                                  beta_schedule_type, seed, randomize_order):
    """
        Run simulated annealing optimization on a Binary Quadratic Model using DWave sampler.

        This function executes simulated annealing optimization on a BQM using DWave's
        SimulatedAnnealingSampler with specified parameters and timing information.

        Parameters:
        -----------
        bqm : object
            Binary Quadratic Model to be optimized
        num_reads : int
            Number of independent runs/samples to generate
        num_sweeps : int
            Total number of sweeps (iterations) for the annealing process
        num_sweeps_per_beta : int
            Number of sweeps to perform at each beta (temperature) value
        beta_range_i : float
            Initial beta value (inverse temperature) for the annealing schedule
        beta_range_f : float
            Final beta value (inverse temperature) for the annealing schedule
        beta_schedule_type : str
            Type of beta schedule ('linear', 'geometric', etc.)
        seed : int
            Random seed for reproducible results
        randomize_order : bool
            Whether to randomize the order of variables during sampling

        Returns:
        --------
        object
            Sampleset containing the optimization results including solutions and energies

        Notes:
        ------
        - Uses DWave's SimulatedAnnealingSampler for quantum-inspired classical optimization
        - Configures the annealing schedule with specified beta range and sweep parameters
        - Disables sample aggregation for detailed result analysis
        - Measures and prints execution time for performance monitoring
        - The beta range defines the temperature schedule (higher beta = lower temperature)
    """

    sa_sampler = dwave.samplers.SimulatedAnnealingSampler()
    beta_range = [beta_range_i, beta_range_f]
    start_time = time.time()
    sampleset = sa_sampler.sample(bqm,
                                  beta_range=beta_range,
                                  num_reads=num_reads,
                                  num_sweeps=num_sweeps,
                                  num_sweeps_per_beta=num_sweeps_per_beta,
                                  beta_schedule_type=beta_schedule_type,
                                  seed=seed,
                                  randomize_order=randomize_order,
                                  aggregate_samples = False
                                  )
    print('simulated annealing:')
    print("--- done in %s seconds ---" % (time.time() - start_time))
    return sampleset


def undo_aggregation_sampleset(sol_set, energies, occup):
    """
    Undo aggregation effects from sampleset by expanding repeated solutions.

    This function reverses the aggregation process that occurs when multiple
    identical solutions are grouped together in simulated annealing samplesets.
    It expands the sampleset back to individual solution instances.

    Parameters:
    -----------
    sol_set : array-like
        Array of solution bit patterns from the sampleset
    energies : array-like
        Array of energy values corresponding to each solution
    occup : array-like
        Array of occurrence counts for each unique solution

    Returns:
    --------
    tuple
        - sol_set: Expanded solution set with individual instances
        - energies: Corresponding expanded energy array
        - occup: Array of ones (each solution now appears once)

    Notes:
    ------
    - The occupation array contains counts of how many times each unique solution appeared
    - This function creates a flattened version where each solution appears as many times
      as it was originally counted
    - Useful for processing samplesets where identical solutions were aggregated for efficiency
    - The returned occup array is reset to all ones since each solution now appears individually

    Algorithm:
    ----------
    1. Create a list of indices where each index is repeated according to its occurrence count
    2. Use these indices to expand all arrays to their original individual solution count
    3. Return expanded arrays with updated occurrence counts

    Example:
    --------
    If occup = [3, 1, 2] (first solution appears 3 times, second 1 time, third 2 times)
    The function creates unpacked_index_list = [0, 0, 0, 1, 2, 2]
    Then returns expanded versions of sol_set, energies, and occup arrays

    Warning:
    --------
    This function modifies the sampleset structure by expanding aggregated solutions
    """

    # Create list of indices repeated according to their occurrence counts
    unpacked_index_list = []
    for i,o_i in enumerate(occup):
        unpacked_index_list += o_i * [i]

    # Print information about the unaggregation process
    print('Undo sampleset aggregation. Total solution number:', len(unpacked_index_list))

    # Return expanded arrays with individual solution instances
    return sol_set[unpacked_index_list], energies[unpacked_index_list], np.ones(len(unpacked_index_list))

def analyse_sampleset(sampleset, decoder, x_intervals, N_elem, N_bits, limit_output_print = 10, to_print=True):
    """
        Analyze a sampleset to extract and process feasible solutions.

        This function processes simulated annealing samples to extract feasible solutions,
        sort them by energy, filter for one-hot encoded feasibility, decode binary
        representations to real value, and optionally print results.

        Parameters:
        -----------
        sampleset : object
            Simulated annealing sampleset containing recorded solutions
        decoder : function
            Function to decode binary bit representations to real concentrations
        x_intervals : array-like
            Interval boundaries for decoding binary representations
        N_elem : int
            Number of elements/components in the mixture
        N_bits : int
            Number of bits used per element in binary encoding
        limit_output_print : int, optional
            Maximum number of solutions to print (default: 10)
        to_print : bool, optional
            Whether to print detailed output (default: True)

        Returns:
        --------
        tuple
            - sol_set: List of decoded feasible solutions
            - energies: Array of energies corresponding to feasible solutions
            - N_feas_sol_found: Number of feasible solutions found

        Notes:
        ------
        - Extracts binary bit representations, energies, and occurrence counts from sampleset
        - Removes aggregated samples using undo_aggregation_sampleset function
        - Sorts solutions by energy (ascending order)
        - Filters solutions to ensure one-hot encoding feasibility (each element has at most one active bit)
        - Decodes binary representations to real concentration values
        - Prints summary information about feasible solutions found
    """

    # Extract raw data from sampleset record
    rec_bits_np = np.array([outs[0] for outs in sampleset.record])
    energies = np.array([outs[1] for outs in sampleset.record])
    occurs = np.array([outs[2] for outs in sampleset.record])

    # Remove aggregation effects from samples
    rec_bits_np, energies, occurs = undo_aggregation_sampleset(rec_bits_np, energies, occurs)

    # Sort solutions by energy (lowest energy first)
    sorting = np.argsort(energies)
    rec_bits_np = rec_bits_np[sorting]
    energies = energies[sorting]


    # Reduction of solution set to one-hot feasible ones (not needed for binary encoding)

    # Create bit position ranges for each element
    parts = [[k * N_bits, (k + 1) * N_bits - 1] for k in range(N_elem)]

    # Check feasibility: each element should have at most one active bit
    feasible = [not (False in ([sum(bits[el[0]:el[1]+1]) <= 1 for el in parts])) for bits in rec_bits_np]

    # Filter to keep only feasible solutions
    rec_bits_np = rec_bits_np[feasible]
    energies = energies[feasible]

    # Print information about remaining feasible solutions
    print(len(rec_bits_np), 'step 1 feasible solutions remain.')
    if len(rec_bits_np) > 0:
        print('best step 1 feasible solution:', energies[0], list(rec_bits_np[0]))

    # decode bits from bin to real value
    sol_set = decoder(chr_parts=parts, bit_array_list=rec_bits_np, boundaries=x_intervals)
    N_feas_sol_found = len(rec_bits_np)

    # Print detailed results if requested
    if to_print:
        for _, s in enumerate(sol_set[0:limit_output_print]):
            s_round = ['%.5f' % conc for conc in s]
            print(s_round, '%1.20e' % sum(s), '%1.10e' % energies[_])

    return sol_set, energies, N_feas_sol_found

