# house-price-predictor

Kaggle House Prices Competition
datasets can be found here: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/overview

## Attempt 1

    My first attempt is located in the dev branch. This attempt yielded a score of 0.14241. It suffered from several fatal flaws like useing a different scaler for the training data and test data, using mean absolute error to evaluate error instead of the loss function, and too much dropout and normalization in the network which prevent it to memorize the training data at all, let alone generalize for the validation data.

## Attempt 2

    This attempt is located in the attempt2 branch and also in the main as it is my current best attempt. I log transformed the numerical data and used the same scaler for the training and test data. I used a strategy of trying to fit the training data as closely as possible then increasing the L2 regularization(weight_decay in optimizer). Balancing this with the batch size allowed me to close the generalization gap. By removing the dropouts in the model, I decreased the number of hyperparameters I needed to consider. I also changed the loss function to MSE(mean square error) which allowed for more precise results, but slower convergence.
