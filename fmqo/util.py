import os

def build_directory(folder):
    try:
        os.makedirs(folder)
    except OSError:
        print('Cannot create output directory: ', folder)
        if os.path.isdir(folder):
            print('>> Instead using existing directory: ', folder)


def build_storage(main_folder, target_property, unique_string):
    tp_string = '_'.join(target_property)
    folder = os.path.join(main_folder, tp_string)
    folder = os.path.join(folder, unique_string)
    build_directory(folder)
    folder_fm_train = os.path.join(folder, 'fm_train')
    build_directory(folder_fm_train)
    folder_opt_results = os.path.join(folder, 'opt_results')
    build_directory(folder_opt_results)
    folder_checkpoint = os.path.join(folder, 'checkpoint')
    build_directory(folder_checkpoint)
    folder_qubo = os.path.join(folder, 'qubo')
    build_directory(folder_qubo)
    print('working directory:', folder)

    return folder, folder_checkpoint, folder_fm_train, folder_qubo, folder_opt_results