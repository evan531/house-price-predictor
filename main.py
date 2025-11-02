import copy
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import torch.nn as nn
import pandas as pd
from sklearn.preprocessing import (
    OneHotEncoder,
    MinMaxScaler,
    LabelEncoder,
    OrdinalEncoder,
)
import torch.optim as optim
import numpy as np
from sklearn.model_selection import train_test_split, KFold


# Save encoder to use in both training and test phase
encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
le = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)


def get_encoded_data(dataset: pd.DataFrame, train: bool):
    """
    Encodes categorical features of given csv file with one hot encoding
    Concatonates the one hot features the the original data
    Drops the categorical features and Id from the data

    params:
        dataset: pd.DataFrame - pandas DataFrame containing the entire dataset
        train: bool - fits the encoder if train is true, otherwise uses the encoder already fitted

    return:
        num_data: pandas.Dataframe - Contains the numerical data
        cat_data: pandas.Datafram - Contains the one-hot encoded categorical data

    """

    categorical_columns = dataset.select_dtypes(include="object").columns.tolist()

    cat_data = []
    data_encoded = pd.DataFrame()
    if train:
        # for col in categorical_columns:

        cat_data = encoder.fit_transform(dataset[categorical_columns])
        cat_data = pd.DataFrame(cat_data)
        data_encoded = pd.concat([data_encoded, cat_data], axis=1)
    else:
        # for col in categorical_columns:

        cat_data = encoder.transform(dataset[categorical_columns])
        cat_data = pd.DataFrame(cat_data)
        data_encoded = pd.concat([data_encoded, cat_data], axis=1)

    # encoded_data = pd.DataFrame(
    #     cat_data, columns=le.get_feature_names_out(categorical_columns)
    # )

    num_data = dataset.drop(categorical_columns, axis=1)
    num_data = num_data.drop("Id", axis=1)

    num_data.fillna(value=0, inplace=True)
    data_encoded.fillna(value=0, inplace=True)

    return num_data, data_encoded


data = pd.read_csv("./data/train.csv")


# Get the numerical data and one-hot-coded categorical data in the form of pandas dataframes
num_data, cat_data = get_encoded_data(data, train=True)
print(num_data.shape)
print(cat_data.shape)

# Extract the sale price as the target
whole_train_targets = num_data.get("SalePrice")

# Drop sale price from feature set
num_data = num_data.drop("SalePrice", axis=1)

# Save scaler for use in training and testing phase
num_scaler = MinMaxScaler()
cat_scaler = MinMaxScaler()

# Normalized the numerical data between 1 and 0
num_data = pd.DataFrame(num_scaler.fit_transform(num_data))
cat_data = pd.DataFrame(cat_scaler.fit_transform(cat_data))
# Log transform the target
# train_targets = np.log1p(train_targets)

# Concatonate one-hot-encoded data with numerical data
whole_train_data = pd.concat([num_data, cat_data], axis=1)
# train_targets = train_targets

# Split into train and validation data
train_data, valid_data, train_targets, valid_targets = train_test_split(
    whole_train_data, whole_train_targets, train_size=0.8, shuffle=True
)

print(train_data.shape)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Convert matrices and vectors into pytorch tensors
train_data = torch.tensor(train_data.values, dtype=torch.float32).to(device)
train_targets = (
    torch.tensor(train_targets.values, dtype=torch.float32).reshape(-1, 1).to(device)
)
valid_data = torch.tensor(valid_data.values, dtype=torch.float32).to(device)
valid_targets = (
    torch.tensor(valid_targets.values, dtype=torch.float32).reshape(-1, 1).to(device)
)

# train_data = torch.nn.functional.normalize(train_data).to(device)
# valid_data = torch.nn.functional.normalize(valid_data).to(device)

"""
Regression model comprising of 2 hidden layer.
Uses batch normalization after input layer and first hidden layer.
Utilize dropout to prevent over parameterization.
"""
model = nn.Sequential(
    nn.Linear(303, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, 128),
    # nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.1),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 1),
).to(device)

# MSE loss converged slower than Huber but yielded more precise results with longer training.
loss_fn = nn.HuberLoss()

# Adam and AdaGrad performed similar, but Adam converged faster
# Raising weight decay with batch size was important to keep generalization gap small
optimizer = optim.Adam(model.parameters(), lr=0.002, weight_decay=5e-4)

# Scheduler is key to acheiving lowest error rate
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)


# Set hyper params
epochs = 1000
batch_size = 64
batch_start = torch.arange(0, len(train_data), batch_size)

min_error = np.inf
best_weights = None
validation_history = []
training_history = []
delta = 10
counter = 0
patience = 5
early_stop = False
# Use pytorch Dataset and Dataloader for more efficient batching
train_dataset = TensorDataset(train_data, train_targets)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

"""
Train and test the model on validation error every epoch.
Save the lowest error and the weights associated with it.
"""
for epoch in range(epochs):
    model.train()
    if early_stop:
        break
    for data_batch, targets_batch in train_loader:
        targets_prediction = model(data_batch)
        loss = loss_fn(targets_prediction, targets_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        training_prediction = model(train_data)
        valid_prediction = model(valid_data)

        validation_error = loss_fn(valid_prediction, valid_targets).item()
        scheduler.step(validation_error)
        training_error = loss_fn(training_prediction, train_targets).item()
        # train_mae = torch.mean(
        #     torch.abs(torch.expm1(training_prediction) - torch.expm1(train_targets))
        # ).item()
        # valid_mae = torch.mean(
        #     torch.abs(torch.expm1(valid_prediction) - torch.expm1(valid_targets))
        # ).item()
        train_mae = torch.mean(torch.abs(training_prediction - train_targets)).item()
        valid_mae = torch.mean(torch.abs(valid_prediction - valid_targets)).item()
        print(
            f"Epoch {epoch:4d} | "
            f"Train Loss: {training_error:.4f} | Valid Loss: {validation_error:.4f} | "
            f"Train MAE: ${train_mae:,.0f} | Valid MAE: ${valid_mae:,.0f}"
        )
        if validation_error < min_error:
            min_error = validation_error
            best_weights = copy.deepcopy(model.state_dict())
        elif validation_error + delta > min_error:
            counter += 1
            if counter > patience:
                early_stop = True
        validation_history.append(validation_error)
        training_history.append(training_error)


# Save model with lowest loss
model.load_state_dict(best_weights)
# whole_train_data = torch.tensor(whole_train_data.values, dtype=torch.float32).to(device)
# whole_train_data = torch.nn.functional.normalize(whole_train_data)
# whole_train_targets = (
#     torch.tensor(whole_train_targets.values, dtype=torch.float32)
#     .reshape(-1, 1)
#     .to(device)
# )

# # whole_train_data = torch.nn.functional.normalize(whole_train_data)

# train_dataset = TensorDataset(whole_train_data, whole_train_targets)
# train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
# model.train()
# for data_batch, targets_batch in train_loader:
#     targets_prediction = model(data_batch)
#     loss = loss_fn(targets_prediction, targets_batch)
#     optimizer.zero_grad()
#     loss.backward()
#     optimizer.step()

torch.save(model.state_dict(), "./models/huber_loss_with_adam_a3.pt")


# Load test data and encode it
test_data = pd.read_csv("./data/test.csv")
test_num_data, test_cat_data = get_encoded_data(test_data, train=False)

# Fit numerical test data with same scaler used on numerical training data
test_num_data = pd.DataFrame(num_scaler.transform(test_num_data))
test_cat_data = pd.DataFrame(cat_scaler.transform(test_cat_data))

test_df = pd.concat([test_num_data, test_cat_data], axis=1)

predictions_df = pd.DataFrame()
predictions_df["Id"] = test_data.get("Id").values

# Convert to tensor
test_df = torch.tensor(test_df.to_numpy(), dtype=torch.float32).to(device)

# test_df = torch.nn.functional.normalize(test_df).to(device)

model = nn.Sequential(
    nn.Linear(303, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, 128),
    # nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 1),
).to(device)

state_dict = torch.load("./models/huber_loss_with_adam_a3.pt")
model.load_state_dict(state_dict)


ensemble_size = 100

model.train()

for module in model.modules():
    if isinstance(module, nn.BatchNorm1d):
        module.eval()

# Make predictinos and save to file
with torch.no_grad():
    # Collect all predictions
    predictions_list = [model(test_df).cpu().numpy() for _ in range(ensemble_size)]

    # Average them
    ensemble_predictions = np.mean(predictions_list, axis=0).flatten()
    # predictions = model(test_df)
    # predictions_df["SalePrice"] = predictions.cpu().numpy().flatten()
    # for i in range(ensemble_size - 1):
    #     predictions = model(test_df)
    #     predictions_df["SalePrice"] += predictions.cpu().numpy().flatten()

    predictions_df["SalePrice"] = ensemble_predictions
    predictions_df.to_csv("./test_target_a4.csv", index=False)

# Plot validation and training loss
plt.plot(validation_history, label="Validation Error")
plt.plot(training_history, label="Training Error")
plt.legend()
plt.show()
