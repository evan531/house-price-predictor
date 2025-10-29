import copy
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import torch.nn as nn
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
import torch.optim as optim
import numpy as np
from sklearn.model_selection import train_test_split


# Save encoder to use in both training and test phase
encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")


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

    if train:
        cat_data = encoder.fit_transform(dataset[categorical_columns])
    else:
        cat_data = encoder.transform(dataset[categorical_columns])

    one_hot_data = pd.DataFrame(
        cat_data, columns=encoder.get_feature_names_out(categorical_columns)
    )

    data_encoded = pd.concat([dataset, one_hot_data], axis=1)

    data_encoded = data_encoded.drop(categorical_columns, axis=1)
    data_encoded = data_encoded.drop("Id", axis=1)

    num_data = dataset.drop(categorical_columns, axis=1)
    num_data = num_data.drop("Id", axis=1)

    num_data.fillna(value=0, inplace=True)

    return num_data, one_hot_data


data = pd.read_csv("./data/train.csv")


# Get the numerical data and one-hot-coded categorical data in the form of pandas dataframes
num_data, cat_data = get_encoded_data(data, train=True)

# Extract the sale price as the target
train_targets = num_data.get("SalePrice")

# Drop sale price from feature set
num_data = num_data.drop("SalePrice", axis=1)

# Save scaler for use in training and testing phase
scaler = MinMaxScaler()

# Normalized the numerical data between 1 and 0
num_data = pd.DataFrame(scaler.fit_transform(num_data))

# Concatonate one-hot-encoded data with numerical data
train_data = pd.concat([num_data, cat_data], axis=1)

# Log transform the target
train_targets = np.log1p(train_targets)

# Split into train and validation data
train_data, valid_data, train_targets, valid_targets = train_test_split(
    train_data, train_targets, train_size=0.8, shuffle=True
)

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

"""
Regression model comprising of 2 hidden layer.
Uses batch normalization after input layer and first hidden layer.
Utilize dropout to prevent over parameterization.
"""
model = nn.Sequential(
    nn.Linear(303, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 1),
).to(device)

# MSE loss converged slower than Huber but yielded more precise results with longer training.
loss_fn = nn.MSELoss()

# Adam and AdaGrad performed similar, but Adam converged faster
# Raising weight decay with batch size was important to keep generalization gap small
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-3)

# Scheduler is key to acheiving lowest error rate
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)


# Set hyper params
epochs = 5000
batch_size = 2048
batch_start = torch.arange(0, len(train_data), batch_size)

min_error = np.inf
best_weights = None
validation_history = []
training_history = []

# Use pytorch Dataset and Dataloader for more efficient batching
train_dataset = TensorDataset(train_data, train_targets)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

"""
Train and test the model on validation error every epoch.
Save the lowest error and the weights associated with it.
"""
for epoch in range(epochs):
    model.train()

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
        train_mae = torch.mean(
            torch.abs(torch.expm1(training_prediction) - torch.expm1(train_targets))
        ).item()
        valid_mae = torch.mean(
            torch.abs(torch.expm1(valid_prediction) - torch.expm1(valid_targets))
        ).item()
        print(
            f"Epoch {epoch:4d} | "
            f"Train Loss: {training_error:.4f} | Valid Loss: {validation_error:.4f} | "
            f"Train MAE: ${train_mae:,.0f} | Valid MAE: ${valid_mae:,.0f}"
        )
        if validation_error < min_error:
            min_error = validation_error
            best_weights = copy.deepcopy(model.state_dict())

        validation_history.append(validation_error)
        training_history.append(training_error)

# Save model with lowest loss
model.load_state_dict(best_weights)

torch.save(model.state_dict(), "./models/huber_loss_with_adam_a2.pt")

# Load test data and encode it
test_data = pd.read_csv("./data/test.csv")
test_num_data, test_cat_data = get_encoded_data(test_data, train=False)

# Fit numerical test data with same scaler used on numerical training data
test_num_data = pd.DataFrame(scaler.fit_transform(test_num_data))

test_df = pd.concat([test_num_data, test_cat_data], axis=1)

predictions_df = pd.DataFrame()
predictions_df["Id"] = test_data.get("Id").values

# Convert to tensor
test_df = torch.tensor(test_df.to_numpy(), dtype=torch.float32).to(device)

model.eval()

# Make predictinos and save to file
with torch.no_grad():
    predictions = model(test_df)
    predictions_df["SalePrice"] = predictions.cpu().numpy()
    predictions_df.to_csv("./test_target_a2.csv", index=False)

# Plot validation and training loss
plt.plot(validation_history, label="Validation Error")
plt.plot(training_history, label="Training Error")
plt.legend()
plt.show()
