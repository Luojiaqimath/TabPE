import logging
import sys
import gc
import optuna
import sys 
sys.path.append("..") 
from models import str2model
from utils.load_data import load_data
from utils.scorer import get_scorer
from utils.timer import Timer
from utils.io_utils import save_results_to_file, save_hyperparameters_to_file, save_loss_to_file
from utils.parser import get_parser
import os
from sklearn.model_selection import StratifiedKFold, train_test_split



def validation(model, X, y, args, current_seed):
    # Record some statistics and metrics
    # X, Y are validation data here
    sc = get_scorer(args)
    train_timer = Timer()
    test_timer = Timer()

    if args.objective == "regression":
        X_train, X_val, y_train, y_val = train_test_split(
                    X, y, test_size=0.1,
                    random_state=current_seed
                    )
    else:
        X_train, X_val, y_train, y_val = train_test_split(
                    X, y, test_size=0.1,
                    random_state=current_seed, stratify=y
                    )
    
    curr_model = model.clone()

    # Train model
    train_timer.start()
    loss_history, val_loss_history = curr_model.fit(X_train, y_train, X_val, y_val) 
    train_timer.end()

    # Test model
    test_timer.start()
    curr_model.predict(X_val)
    test_timer.end()
    
    # Compute scores on the output
    sc.eval(y_val, curr_model.predictions, curr_model.prediction_probabilities)

    # print("Finished cross validation")
    return sc, (train_timer.get_average_time(), test_timer.get_average_time())


class Objective(object):
    def __init__(self, args, model_name, X, y, current_seed):
        # Save the model that will be trained
        self.model_name = model_name

        # Save the trainings data
        self.X = X
        self.y = y
        self.current_seed = current_seed
        self.args = args

    def __call__(self, trial):
        # Define hyperparameters to optimize
        trial_params = self.model_name.define_trial_parameters(trial, self.args)

        # Create model
        model = self.model_name(trial_params, self.args)

        # Cross validate the chosen hyperparameters
        sc, time = validation(model, self.X, self.y, self.args, self.current_seed)


        return sc.get_objective_result()



def main(args, n_seeds=5):
    print("Start hyperparameter optimization")
    X, y = load_data(args)
    model_name = str2model(args.model_name)
    
    original_seed = args.seed 
    sc = get_scorer(args)
    train_timer = Timer()
    test_timer = Timer()
    
    for seed_idx in range(n_seeds):
        current_seed = original_seed + seed_idx  

        if args.objective == "regression":
            X_train_val, X_test, y_train_val, y_test = train_test_split(
                X, y, test_size=0.2, random_state=current_seed
            )
        else:
            X_train_val, X_test, y_train_val, y_test = train_test_split(
                X, y, test_size=0.2, random_state=current_seed, stratify=y
            )
        
        optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))
        study_name = f"{args.model_name}_{args.dataset}_seed{current_seed}"
        sampler = optuna.samplers.TPESampler(seed=current_seed)
        study = optuna.create_study(direction=args.direction,
                                    sampler=sampler,
                                    study_name=study_name,
                                    load_if_exists=False,
                                    )
        study.optimize(Objective(args, model_name, X_train_val, y_train_val, current_seed),
                    n_trials=args.n_trials,
                    timeout=36000,
                    gc_after_trial=True, 
                    )
        
        print("Best parameters:", study.best_trial.params)
        

        print("\nTraining final model with best parameters...")
        best_model = model_name(study.best_trial.params, args)
        
        # for early stopping, we need a validation set from training data
        if args.objective == "regression":
            X_train_final, X_val_final, y_train_final, y_val_final = train_test_split(
                X_train_val, y_train_val, test_size=0.1,
                random_state=current_seed
            )
        else:
            X_train_final, X_val_final, y_train_final, y_val_final = train_test_split(
                X_train_val, y_train_val, test_size=0.1,
                random_state=current_seed, stratify=y_train_val
            )

        # Train model
        train_timer.start()
        loss_history, val_loss_history = best_model.fit(X_train_final, y_train_final, X_val_final, y_val_final) 
        train_timer.end()

        del loss_history, val_loss_history
        gc.collect()
        
        # Test model
        test_timer.start()
        best_model.predict(X_test)
        test_timer.end()
        
        # Compute scores on the output
        sc.eval(y_test, best_model.predictions, best_model.prediction_probabilities)
        
        del best_model, study
        del X_train_val, X_test, y_train_val, y_test
        del X_train_final, X_val_final, y_train_final, y_val_final
        gc.collect()
        
    save_results_to_file(args, sc.get_results(),
                             train_timer.get_average_time(), test_timer.get_average_time(),
                             )
    



if __name__ == "__main__":
    parser = get_parser()
    parser.add('-c', '--config',
               required=True,
               is_config_file_arg=True,
               help='config file path')
    parser.add('--model_name', type=str, required=True,
               help="Name of the model that should be trained")
    arguments = parser.parse_args()
    if isinstance(arguments.gpu_ids, int):
        arguments.gpu_ids = [arguments.gpu_ids]
    main(arguments)

# train all
config_path = '../config/'
for data_name in os.listdir(config_path):
    try:
        parser = get_parser()
        parser.add('-config', '--config',
                            is_config_file_arg=True,
                            help='config file path',
                            default=config_path+"{}".format(data_name))  
        parser.add('--model_name',
                            default='XGBoost', # CatBoost, LightGBM, and other deep learning models
                            help="Name of the model that should be trained")
        arguments = parser.parse_args()
        main(arguments)
    except:
        pass
    continue
