import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from scipy.sparse import csr_matrix
from data_preprocessing import register_all
from sklearn.preprocessing import StandardScaler


# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define a simple PyTorch model for multi-output regression
class LinearRegressionModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearRegressionModel, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)
    
    def forward(self, x):
        return self.linear(x)

model_path = "./models/linearRegression2.pt"

# Load the data
X, y = register_all()

# Convert to sparse matrix to use less RAM but can affect score
#X = csr_matrix(X)

# Polynomial features transformation (same as sklearn's PolynomialFeatures)
poly = PolynomialFeatures(degree=5)
X = poly.fit_transform(X)
X = StandardScaler().fit_transform(X)

# Split the data
X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.2, random_state=40)

# Convert the data to NumPy arrays and then to PyTorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
Y_train_tensor = torch.tensor(Y_train.values, dtype=torch.float32).to(device)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
Y_test_tensor = torch.tensor(Y_test.values, dtype=torch.float32).to(device)

# Initialize the model, loss function, and optimizer
input_dim = X_train_tensor.shape[1]
output_dim = Y_train_tensor.shape[1]
model = LinearRegressionModel(input_dim, output_dim).to(device)
criterion = nn.MSELoss()  # Mean Squared Error Loss
#optimizer = optim.AdamW(model.parameters(), lr=0.3)  # AdamW optimizer
#optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)  # SGD optimizer
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5, amsgrad=True)  # AdamW optimizer

# Training the model
num_epochs = 1000
for epoch in range(num_epochs):
    model.train()
    
    # Forward pass
    outputs = model(X_train_tensor)
    loss = criterion(outputs, Y_train_tensor)
    
    # Backward pass and optimization
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# Save the model
torch.save(model.state_dict(), model_path)

# Evaluation
model.eval()
with torch.no_grad():
    Y_pred_tensor = model(X_test_tensor)
    Y_pred = Y_pred_tensor.cpu().numpy()
    Y_test = Y_test_tensor.cpu().numpy()

# Calculate metrics
r2 = r2_score(Y_test, Y_pred, multioutput="raw_values")
mse = mean_squared_error(Y_test, Y_pred, multioutput="raw_values")
mae = mean_absolute_error(Y_test, Y_pred, multioutput="raw_values")

# Print results
print(f"R^2 score per label: {r2}")
print(f"Mean Squared Error per label: {mse}")
print(f"Mean Absolute Error per label: {mae}")

# Metrics for all labels
r2_avg = r2_score(Y_test, Y_pred)
mse_avg = mean_squared_error(Y_test, Y_pred)
mae_avg = mean_absolute_error(Y_test, Y_pred)

print(f"\nAverage R^2 score: {r2_avg}")
print(f"Average Mean Squared Error: {mse_avg}")
print(f"Average Mean Absolute Error: {mae_avg}")

# Submission Generation
X_test_submission = pd.read_csv("./data/X_test.csv")
#X_test_sub = csr_matrix(X_test_submission.copy().drop("Id", axis=1)) # Convert to sparse matrix to use less RAM but can affect score
X_test_sub = X_test_submission.copy().drop("Id", axis=1)
X_test_sub = poly.transform(X_test_sub)
X_test_sub_tensor = torch.tensor(X_test_sub, dtype=torch.float32).to(device)


with torch.no_grad():
    submission_pred = model(X_test_sub_tensor)
    submission = pd.DataFrame(submission_pred.cpu().numpy())

submission.to_csv("./data/submission.csv")
