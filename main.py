"""
Main script to run the Factorization Machine + QUBO Optimization (FM+QO) pipeline.

This script orchestrates the complete workflow for non-convex multi-objective alloy optimization:
1. Configuration loading and parameter setup
2. Data preparation and encoding
3. Factorization Machine training
4. QUBO model generation
5. Optimization using simulated annealing
6. Solution evaluation using property models
7. Adaptive learning loop for iterative improvement

The pipeline supports both standard and CGFM (Constraint Guided Feature Mapping) coordinate systems
and handles multi-objective optimization with the DDTS (Data-Driven Tchebycheff Scalarization) ansatz or the
regular Weighted-Sum scalarization technique.

Usage:
    python main.py -c config_file.conf -s parameter -u unique_identifier

Example:
    python main.py -c config_w_CGFM.conf -s 2 -u cde9411k3
"""

import subprocess
import time
import os
import numpy as np
import pandas as pd
import json
import shutil
import configparser
import argparse

from fmqo import fm_to_qubo
from fmqo import run_optimization, analyse, create_multi_phase_design
from fmqo.coding import (x_to_1hot_all0, x_to_1hot_all0_flex_CGFM_c, coding_env,
                         decode_list_1hot_all0_flex_CGFM_c, decode_list_1hot_all0_to_x)
from fmqo.util import build_storage

# Command-line argument parsing
parser = argparse.ArgumentParser(
    description='Main script to run the FM+QO pipeline.',
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog="""
Examples:
  python main.py -c conf_file.conf -s 2 -u cde9411k3 
  python main.py --config-file conf_file.conf --spec_data-folder 2 --unique-id cde9411k3 
        """
)
parser.add_argument('-c', '--config-file', required=True, help='configuration file path')
parser.add_argument('-s', '--spec-data-folder', required=True, help='Parameter 2 description')
parser.add_argument('-u', '--unique-id', required=True, help='Unique string for directory build')

args = parser.parse_args()

# Read config file
config = configparser.ConfigParser()
config.read(os.path.join('config',args.config_file))

# Extract command-line arguments
unique_string = args.unique_id
statistics_rep_id = int(args.spec_data_folder)

# Configuration parameters from config file
main_folder = config.get('DEFAULT', 'work_dir')
data_folder = config.get('DEFAULT', 'data_dir')
save_bqm = config.getboolean('DEFAULT', 'save_bqm')

# Basic configuration
use_CGFM = config.getboolean('BASIC', 'use_CGFM')
N_elem = config.getint('BASIC', 'N_elem')
N_bits = config.getint('BASIC', 'N_bits')

# Multi-Objective Optimization configuration (general)
use_DDTS = config.getboolean('MOO', 'use_DDTS')
randomize_DDTS = config.getboolean('MOO', 'randomize_DDTS')
DDTS_utopia_param_1 = config.getfloat('MOO', 'DDTS_utopia_param_1')

# Active Learning Algorithm configuration
known_optimal_sol = [float(x.strip()) for x in config.get('AL', 'known_optimal_sol').split(',')]
exit_once_optimum_found = config.getboolean('AL', 'exit_once_optimum_found')
replace_sol_by_rand = config.getboolean('AL', 'replace_sol_by_rand')
REP_NUM = config.getint('AL', 'REP_NUM')
num_max_sol_takeover = config.getint('AL', 'num_max_sol_takeover')
init_data_set_size = config.getint('AL', 'init_data_set_size')

# Factorization Machine configuration
feature_scaling_type = config.get('FM', 'feature_scaling_type')
fm_rank = config.getint('FM', 'fm_rank')
fm_init_stdev = config.getfloat('FM', 'fm_init_stdev')
fm_l2_reg_w = config.getfloat('FM', 'fm_l2_reg_w')
fm_l2_reg_V = config.getfloat('FM', 'fm_l2_reg_V')
num_train_iter = config.getint('FM', 'num_train_iter')
num_optuna_iter = config.getint('FM', 'num_optuna_iter')

# QUBO Solver configuration
penalty_factors = [config.getfloat('OPT', 'penalty_1'),
                   config.getfloat('OPT', 'penalty_2')]
# [step 1 penalty, step 2 penalty]
# where step 1 = "one-hot" feasibility; step 2 = feasibility of alloy design with sum_i f_i = 100.0
# one-hot encoding:  [ps_1, ps_2]
# binary encoding:   [0.0,  ps_2]
num_reads = config.getint('OPT', 'num_reads')     # 1000
num_sweeps = config.getint('OPT', 'num_sweeps')   # 3000
num_sweeps_per_beta = config.getint('OPT', 'num_sweeps_per_beta')   # 1

# Multi-objective configuration (problem definition)
moo_problem = config.getboolean('MOO', 'moo_problem')
if moo_problem:
    target_property = [x.strip() for x in config.get('OPT', 'target_properties').split(',')]
    w = [x.strip() for x in config.get('OPT', 'target_property_weights').split(',')]
    typ = [x.strip() for x in config.get('OPT', 'target_property_opt_type').split(',')]
else:
    target_property = [config.get('OPT', 'target_properties')]
    w = [1.0]
    typ = [config.get('OPT', 'target_property_opt_type')]

# Property model definition
property_model = create_multi_phase_design.fom_Al_Si_Mg2Si_Al3Ni_Al2Cu
print('Design evaluation based on property model:', property_model)

# Adjust degree of freedom count for CGFM usage
N_elem -= int(use_CGFM)
if use_CGFM:
    x_intervals = [[0., np.pi/2. + 10.**-15]] * N_elem
else:
    x_intervals = [[0., 100.]] * N_elem

# Initialize the encoding environment
c_env = coding_env(N_CGFM_coord=N_elem - int(not use_CGFM))
# Define a probability for choosing the coordinate assignment according to distance correlation instead of shuffling
c_env.p_smart = 0.0

if use_CGFM:
    c_env.p_smart = config.getfloat('CGFM', 'CGFM_prob_dc')

# Set encoding and resolution parameters
encoding = x_to_1hot_all0
if use_CGFM:
    CGFM_discretization_type = config.get('CGFM', 'CGFM_discretization_type').strip()
    if CGFM_discretization_type == 'uniform':
        encoding = x_to_1hot_all0
    elif  CGFM_discretization_type == 'adapted':
        encoding = x_to_1hot_all0_flex_CGFM_c
    else:
        print('Invalid discretization scheme in config file. Use \'uniform\' or \'adapted\'.')

#ratio_resolution = 100.0 / float(N_bits)

# Set random seed for reproducibility
numpy_seed = np.random.randint(0, 10 ** 6)
np.random.seed(numpy_seed)
rand_array = []

# Initialize dictionaries for target property weights and optimization types
dict_tp_weights = {}
dict_opt_type = {}
dict_tp_utopias = {}
for i,tp in enumerate(target_property):
    dict_tp_weights[tp] = float(w[i])
    dict_opt_type[tp] = typ[i]

print('Pareto weights, optimization types:',dict_tp_weights, dict_opt_type)

# Create unique directory structure for this run
print('Unique token generated:', unique_string)
folder, folder_checkpoint, folder_fm_train, folder_qubo, folder_opt_results = build_storage(main_folder, target_property, unique_string)
subprocess.call(['cp', args.config_file, folder])

# Shuffle coordinate assignments for randomness
c_env.shuffle_CGFM_coord() # introduce random CGFM coordinate assignments
c_env.shuffle_cart_coord()  # introduce random Cartesian coordinate assignments
c_env.print()

# Set data file path
data_file = os.path.join(data_folder, f'{statistics_rep_id}', f'input_{init_data_set_size}_{statistics_rep_id}.txt')

# Open log files for tracking optimization progress
f_chron = open(os.path.join(folder , f'chron_opt_'+'_'.join([ tp[0:3]+'%.2f'%dict_tp_weights[tp] for tp in target_property])+'.txt'), "w")
f_rand = open(os.path.join(folder_qubo, f'_rng.txt'), "w")

print('\nElements:', N_elem)
print('Bits:', N_elem,'x',N_bits)
print(f'encoding {encoding}')
print(f'x_intervals {x_intervals}')

# Start timing
overall_starting_time = time.time()
print('New loop started at', overall_starting_time)

# Main optimization loop variables
terminate = False
initial_step = True
N_rep_wo_result = 0

# Main Active Learning loop
for rep in range(REP_NUM):

    rep -= N_rep_wo_result
    feas_sol_found = True
    rand_array = np.random.randint(0, 10 ** 6, 3)
    f_rand.write(f'{rep}\t{rand_array}\n')
    f_rand.flush()

    print(10*('\tAL iteration #: '+str(rep)))
    print(unique_string)


    ######################################################################
    # STEP 1: Generation of the qubo based on the raw data and the fm algorithm
    ######################################################################

    if initial_step:
        print('Initializing the QUBO once.')
        # Initialize QUBO object with all configuration parameters
        qubo = fm_to_qubo.QUBO_FM_alloy_data(
                           dict_opt_type=dict_opt_type,
                           target_property=target_property,
                           dict_tp_weights=dict_tp_weights,
                           data_file = data_file,
                           coding_environment=c_env,
                           N_elem=N_elem,
                           N_bits=N_bits,
                           penalty_factors=penalty_factors,
                           encoder=encoding,
                           x_intervals=x_intervals,
                           rand_array=rand_array,
                           feature_scaling_type=feature_scaling_type,
                           DDTS_utopia_param_1=DDTS_utopia_param_1,
                           fm_rank = fm_rank,
                           fm_init_stdev = fm_init_stdev,
                           fm_l2_reg_w = fm_l2_reg_w,
                           fm_l2_reg_V = fm_l2_reg_V,
                           n_iter=num_train_iter,
                           optimize_training = True,
                           n_trials_optuna=num_optuna_iter,
                           id = 0
                            )

        # Load data using appropriate method based on CGFM usage
        if use_CGFM:
            qubo.load_data_from_file_convert_to_CGFM()
        else:
            qubo.load_data_from_file_m_obj()

        print('qubo.X[-1]:',qubo.X[-1])
        # Write header to chronological log file
        f_chron.write('cycle#,' + (','.join(qubo.interest_list)) + ',' + (','.join([sc+'_optsol' for sc in qubo.interest_list[:N_elem+int(use_CGFM)]]))  + ',replaced_sol,dead_cycle#,ts_1,ts_2' + '\n')

    # Encode data and prepare for QUBO generation
    print('qubo.X[-1]:', qubo.X[-1])
    qubo.encode_data(qubo.encoder, rescaling=True, info=False)
    print('Data encoding done.')
    print('qubo.X_enc[-1]:', qubo.X_enc[-1])
    print('encoder:', qubo.encoder)
    print('p_dc:', c_env.p_smart)
    print('Adapted grid meshing:', qubo.grid_points)

    # Apply DDTS transformation if enabled
    if use_DDTS:
        qubo.DDTS_transform_tp(utopias_dict=dict_tp_utopias,
                                      randomize_DDTS=randomize_DDTS,
                                      info=False)

    # Generate random weights for Weighted-Sum scalarization method, if needed
    if not use_DDTS and len(target_property) > 1 and not np.sum(list(dict_tp_weights.values())) > 0.0:
        # change to randomized weights in cases of using regular scalarization and sum(Pareto weights) is
        # set up as zero or negative:
        weights = qubo.generate_random_weights(num_tp=len(target_property))
        qubo.dict_tp_weights = {tp: weights[i_tp] for i_tp, tp in enumerate(target_property)}
        print('\nOverwrite Pareto weights with random:', qubo.dict_tp_weights, '\n')

    # Generate the QUBO model based on the FM with the encoded data
    qubo.id = rep
    qubo.rand_array = rand_array # overwrite random numbers
    qubo.run_to_qubo()
    print('QUBO modeling of data done.')

    # Record time stamp for performance tracking
    time_stamp_1 = ((time.time() - overall_starting_time) / 60. / 60.)

    # Save QUBO objects if requested
    if save_bqm:
        # save relevant QUBO objects in json files
        chk_point_dict = {'interest_list':qubo.interest_list,
                          'data_chronology_df':qubo.data_chronology_df.to_dict(),
                            'X':qubo.X.tolist(),
                              'Y_raw':qubo.Y_raw.tolist(),
                              'w_wo_const':qubo.w_copy.tolist(),
                              'w0_wo_const': qubo.w0_copy,
                              'V_ij_wo_const': qubo.V_ij_copy.tolist(),
                                'w_w_const': qubo.w.tolist(),
                                'w0_w_const': qubo.w0,
                                'V_ij_w_const': qubo.V_ij.tolist(),
                          'final_QUBO_scaling_factor': qubo.final_QUBO_scaling_factor,
                          }
        json.dump(chk_point_dict, open(os.path.join(folder_checkpoint, f'fm_to_qubo_{rep}.json'),'w'))
        print('\nQUBO objects stored to file.')

        # Save the latest BQM to file
        with open(os.path.join(folder_checkpoint, f'bqm_{rep}_{rand_array[0]}.txt'), 'wb') as f_bqm:
           shutil.copyfileobj(qubo.bqm.to_file(), f_bqm)
           print('BQM stored to file.\n')
        f_bqm.close()


    initial_step = False

    ######################################################################
    # STEP 2:  Start the simulated annealing algorithm to determine the QUBO solution
    ######################################################################

    # Configure simulated annealing parameters
    seed_sa = np.random.randint(0, 10 ** 6)
    print('Seed for Sim. Ann.:', seed_sa)
    beta_schedule_type = 'geometric'
    beta_range_i, beta_range_f = run_optimization.analyse_bqm_for_beta_minmax(qubo.bqm)
    print('beta_range_i, beta_range_f:', beta_range_i, beta_range_f)
    randomize_order = True
    limit_output_print = 10
    print('Running the simulated annealing.. from [k_BT], to [k_BT], #incr:', beta_range_i**-1, beta_range_f**-1, num_sweeps )

    # Execute simulated annealing optimization
    start_time = time.time()
    sim = run_optimization.run_simulated_annealing(bqm=qubo.bqm,
                                        num_reads=num_reads,
                                        num_sweeps=num_sweeps,
                                        num_sweeps_per_beta=num_sweeps_per_beta,
                                        beta_range_i=beta_range_i,
                                        beta_range_f=beta_range_f,
                                        beta_schedule_type=beta_schedule_type,
                                        seed=seed_sa,
                                        randomize_order=randomize_order
                                                         )

    # Save optimization results
    opt_results_dict = {'sample':sim.record['sample'].tolist(),
                        'energy':sim.record['energy'].tolist(),
                        'num_occurrences':sim.record['num_occurrences'].tolist(),
                        'params': {'beta_range_i':beta_range_i,
                                   'beta_range_f':beta_range_f,
                                   'num_reads':num_reads,
                                   'num_sweeps':num_sweeps,
                                   'num_sweeps_per_beta':num_sweeps_per_beta,
                                   'beta_schedule_type':beta_schedule_type,
                                   'seed_sa':seed_sa
                                   }
                        }
    json.dump(opt_results_dict, open(os.path.join(folder_opt_results, f'SA_opt_res_{rep}.json'), 'w'))

    print(sim.first)

    # Analyze optimization results
    sol_set, energies, N_feas_sol_found = run_optimization.analyse_sampleset(
        sampleset=sim,
        decoder=qubo.decoder,
        x_intervals=x_intervals,
        N_elem=N_elem,
        N_bits=N_bits,
        limit_output_print=limit_output_print
                         )
    num_sol = num_reads

    # Check for feasible solutions
    if N_feas_sol_found == 0:
        feas_sol_found = False
        print('NO FEASIBLE SOLUTION FOUND BY SA. > Repeat modeling and optimization.')

    print("--- done in %s seconds ---" % (time.time() - start_time))
    time_stamp_2 = ((time.time() - overall_starting_time) / 60. / 60.)


    ######################################################################
    # STEP 3: Evaluation of the solution design(s) obtained from the optimization by using the property models
    ######################################################################

    if feas_sol_found:
        best_step_1_feas_sol = sol_set[0]
        best_step_1_feas_sol_energy = energies[0]

        # Check physical feasibility (sum to 100%)
        if use_CGFM:
            feasible = [-10**-10 < np.sum(s)-100.0 < 10**-10 for s in c_env.CGFM_to_ratio(sol_set, dim_x=N_elem+1) ]
        else:
            feasible = [-10 ** -10 < np.sum(s) - 100.0 < 10 ** -10 for s in sol_set]
        sol_set = sol_set[feasible]
        energies = energies[feasible]
        N_feas2_sol_found = len(sol_set)
        print(len(sol_set), 'step 2 feasible solutions remain.')
        if N_feas2_sol_found > 0:
            best_step_1_2_feas_sol = sol_set[0]
            best_step_1_2_feas_sol_energy = energies[0]

        else:
            feas_sol_found = False
            print('No solutions found with sum = 100 % >> repeat modeling and optimization.')

    # Handle feasible solutions
    if feas_sol_found:
        # Remove duplicate designs
        sol_unique, indices = np.unique(sol_set, axis=0, return_index=True)
        N_unique_sol_found = len(sol_set)
        if len(indices) < len(sol_set):
            # If there are duplicates, shrink the solution set accordingly,
            # but keep the original (energetically ascending) sorting:
            orig_sorting = np.sort(indices)
            sol_set = sol_set[orig_sorting]
            N_unique_sol_found = len(sol_set)
        print(len(sol_set), 'unique (non-duplicate) solutions remain.')

        # Save optimization results
        json.dump({'num_sol':num_sol,
                   'num_step_1_feas_sol':N_feas_sol_found,
                   'num_step_2_feas_sol':N_feas2_sol_found,
                   'num_unique': N_unique_sol_found,
                   'best_step_1_feas_sol':list(best_step_1_feas_sol),
                   'best_step_1_feas_sol_energy': str(best_step_1_feas_sol_energy),
                    'best_step_1_2_feas_sol':list(best_step_1_2_feas_sol),
                   'best_step_1_2_feas_sol_energy': str(best_step_1_2_feas_sol_energy),
                   'applied_QUBO_scaling_factor': qubo.final_QUBO_scaling_factor,
                   }, open(os.path.join(folder_opt_results, f'opt_feas_{rep}.json'), 'w'))

        print('Best design found in cycle', str(rep)+':\t\t'+','.join(['%.5f' % k for k in sol_set[0]]) + '\n')
        if use_CGFM:
            print('best in ratios:',
                  str(rep) + ':\t\t' + ','.join(['%.5f' % k for k in c_env.CGFM_to_ratio([sol_set[0]], dim_x=N_elem+1)[0]]) + '\n')

        # Prepare new designs for property evaluation
        new_designs = [sol_set[0]]

        # Take multiple solutions, if available and enabled
        if len(sol_set) > 1:
            new_designs = sol_set[0: np.min([len(sol_set), num_max_sol_takeover])]

        N = len(new_designs)

        # Copy optimization results for logging
        new_designs_copy = np.copy(new_designs)
        # Caution: new_designs and new_designs_copy are in CGFM coordinates (if used)

        sol_repl = [0] * len(new_designs)

        # Replace duplicates if requested
        if replace_sol_by_rand:
            print('Check for duplicates:')
            # Replace duplicates within new_designs array
            sol_repl = analyse.replace_duplicates_in_place(n=N_elem+int(use_CGFM),
                                                      existing_set=qubo.X,
                                                      c_env=c_env,
                                                      use_CGFM= use_CGFM,
                                                      data_points_to_proof=new_designs,
                                                      f_gen=analyse.generate_random_composition_design)

        # Convert coordinates if using CGFM
        if use_CGFM:
            new_designs_CGFM = new_designs.copy()
            new_designs = c_env.CGFM_to_ratio(new_designs, dim_x = N_elem + 1)
            new_designs_copy = c_env.CGFM_to_ratio(new_designs_copy, dim_x = N_elem + 1)
            print('new_designs (ratios)', new_designs)

        # Call property models for new alloy designs
        print('Calling property models:')
        fom_values = [property_model(
                                  design=dt_pnt_i,
                                  to_calc=target_property) for dt_pnt_i in new_designs]

        # Log results to chronological file
        for i in range(N):
            line = (','.join(['%.5e' % k for k in new_designs[i]])) + ',' + (','.join(['%.5f' % k for k in fom_values[i]])) + ',' + (
                ','.join(['%.5e' % el for el in new_designs_copy[i]]))
            f_chron.write(str(rep) + ',' + line + ',' + str(sol_repl[i]) + ','+ str(N_rep_wo_result) + ',%.5e' % time_stamp_1 + ',%.5e' % time_stamp_2+ '\n')
            print(line)

        # Prepare data for next iteration
        fom_values_reshapes = np.array(fom_values).reshape((-1,len(target_property)))
        if use_CGFM:
            df = pd.DataFrame(
                np.concatenate((new_designs, fom_values_reshapes), axis=1),
                                columns=qubo.interest_list)

            print(df)
            new_data = np.concatenate((new_designs_CGFM, fom_values_reshapes), axis=1) # still in CGFM coord
        else:
            new_data =pd.DataFrame(np.concatenate((new_designs, fom_values_reshapes), axis=1),
                                columns=qubo.interest_list)
            print(new_data)

        ######################################################################
        # STEP 4: Prepare next AL iteration, starting with the FM
        ######################################################################

        # Check for convergence if known optimum is specified
        if exit_once_optimum_found:
            # Check for sudden end, if known optimum is found
            found_optimum = analyse.found_duplicate_in_set(data_point=known_optimal_sol, existing_set=new_designs)
            if found_optimum:
                # exit signal
                terminate = True

    # Restore original multi-objective problem for next iteration, if using the DDTS scalarization
    if use_DDTS:
        print('Restore original TPs.')
        print('qubo.Y[0]:',qubo.Y[0])
        qubo.DDTS_reset_tp(target_property=target_property, dict_opt_type=dict_opt_type)
        if not feas_sol_found:
            # restore Y to multi-objetive using the Y_raw data, in case the optimization didn't find any result
            print('restore Y to multi-objetive using the Y_raw data')
            qubo.reset_scaled_mo_Y_from_DDTS()
        print('qubo.Y[0]:', qubo.Y[0])

    # Merge old and new data for next iteration
    if feas_sol_found:
        print('merging existing with new data')
        qubo.augment_raw_data_2(new_data=new_data,
                                target_property=target_property,
                                use_CGFM=use_CGFM)
        print('optimization chronology:', qubo.data_chronology_df)

    # Handle failed iterations
    if not feas_sol_found:
        N_rep_wo_result += 1
    f_chron.flush()

    # Terminate if convergence criteria met
    if terminate:
        # terminate the AL before maximum iteration number is reached and finish process properly
        break

# Final cleanup and reporting
overall_end_time = time.time()
print('overall time used [h]:', (overall_end_time-overall_starting_time) / 60. / 60.)
print('used directory:', folder)
f_chron.write('overall time used [h]: ' +str((overall_end_time-overall_starting_time) / 60. / 60.)  + '\n')
f_chron.close()

