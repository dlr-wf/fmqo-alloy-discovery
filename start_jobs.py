import os.path
import subprocess
from multiprocessing import Pool
import secrets


def run(parameter):
    """
    Execute the main.py pipeline with specified parameters in a separate process.

    This function creates a unique execution folder, runs the main.py script with
    specific configuration and parameters, and captures output to a specific folder
    and log file.

    Parameters:
    -----------
    parameter : int
        Unique identifier for this execution instance (for using different initial
        datasets indexed from 1 to 20)

    Returns:
    --------
    None
        Executes subprocess and writes output to log file

    Notes:
    ------
    - Generates unique folder name with token to avoid conflicts
    - Runs main.py with specific configuration and parameters
    - Captures both stdout and stderr to log file
    - Creates separate execution environment for each parameter
    - Allows for parallel execution

    Example:
    --------
    For parameter=1:
    - Creates e.g. folder 'prod_1_a1b2c3d4e5'
    - Runs 'python main.py -c config_w_CGFM.conf -u prod_1_a1b2c3d4e5 -s 1'
    - Uses the dataset in subfolder /1
    - Logs output to 'print_log/prod_1_a1b2c3d4e5.out'
    """
    token = secrets.token_hex(5)
    folder = 'prod_' + str(parameter) + '_' + token
    f = open(os.path.join('print_log', folder+'.out'),'w')
    subprocess.call(['python', '-u', 'main.py',
                     '-c', 'config_MO_w_DDTS.conf',
                     '-u', folder,
                     '-s', str(parameter)],
                    stdout=f, stderr=f)
    print(folder,'done.')


start_with = 1
do_for = 1

if __name__ == '__main__':

    with Pool(do_for) as p:
        p.map(run, [i for i in range(start_with, start_with + do_for)])


