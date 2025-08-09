import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

print(torch.__version__)
# Select acceleration device
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps") # Metal Performance Shaders
else:
    device = torch.device("cpu")

print(f'Using device: {device}')

df = pd.read_csv('./Titanic-Dataset.csv')
df = df.drop(labels='PassengerId', axis=1)
df = df.drop(labels='Ticket', axis=1)
df = df.drop(labels='Cabin', axis=1)
df = df.drop(labels='Name', axis=1)

# turn the sex into a numeric value, 1 for male 0 for female
df['Sex'] = df['Sex'].map({'male': 1, 'female': 0})
df['Embarked'] = df['Embarked'].map({'S': 1, 'C': 2, 'Q': 3})
df = df.dropna()

df_copy = df.copy()
df['Fare'] = df['Fare'] / df['Fare'].abs().max()
df.head()

# Create test training split
X = np.array(df.iloc[:, 1:])
Y = np.array(df.iloc[:, 0])

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)
X_test, X_val, Y_test, Y_val = train_test_split(X_test, Y_test, test_size=0.5)


# Create the Dataset object
class TitanicDataset:
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32).to(device)
        self.Y = torch.tensor(Y, dtype=torch.float32).to(device)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


train = TitanicDataset(X_train, Y_train)
test = TitanicDataset(X_test, Y_test)
valid = TitanicDataset(X_val, Y_val)
train_loader = DataLoader(train, batch_size=8, shuffle=True)
test_loader = DataLoader(test, batch_size=8, shuffle=True)
validation_loader = DataLoader(valid, batch_size=8, shuffle=True)


class TitanicPredictionModel(nn.Module):
    def __init__(self):
        super(TitanicPredictionModel, self).__init__()

        self.input = nn.Linear(X.shape[1], 10)
        self.linear = nn.Linear(10, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.input(x)
        x = self.linear(x)
        return self.sigmoid(x)


model = TitanicPredictionModel().to(device)

EPOCHS = 20
LR = 1e-2

criterion = nn.BCELoss()
optimizer = Adam(model.parameters(), lr=LR)

for epoch in range(EPOCHS):
    total_acc_train = 0
    total_loss_train = 0
    total_acc_val = 0
    total_loss_val = 0

    for inputs, labels in train_loader:
        prediction = model(inputs).squeeze(1)
        batch_loss = criterion(prediction, labels)

        total_loss_train += batch_loss.item()
        acc = (prediction.round() == labels).sum().item()

        total_acc_train += acc

        batch_loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    with torch.no_grad():
        for inputs, labels in validation_loader:
            prediction = model(inputs).squeeze(1)
            batch_loss = criterion(prediction, labels)

            total_loss_val += batch_loss.item()
            acc = (prediction.round() == labels).sum().item()

            total_acc_val += acc

    print(
        f'''Epoch no. {epoch + 1} \nTrain Loss: {total_loss_train / 1000:.4f} Train Accuracy: {(total_acc_train / (train.__len__()) * 100):.4f} Validation Loss: {total_loss_val / 1000:.4f} Validation Accuracy: {(total_acc_val / (valid.__len__()) * 100):.4f}''')
    print("=" * 50)

with torch.no_grad():
    total_loss_test = 0
    total_acc_test = 0
    for inputs, labels in test_loader:
        prediction = model(inputs).squeeze(1)

        batch_loss_test = criterion(prediction, labels)
        total_loss_test += batch_loss_test.item()
        acc = (prediction.round() == labels).sum().item()
        total_acc_test += acc

print(f"Accuracy Score is: {round((total_acc_test / X_test.shape[0]) * 100, 2)}%")


def predict(Pclass, Sex, Age, SibSp, Parch, Fare, Embarked):
    Fare = Fare / df['Fare'].abs().max()  # normalize fare
    data = torch.Tensor([Pclass, Sex, Age, SibSp, Parch, Fare, Embarked]).to(device)
    with torch.no_grad():
        output = model(data).item()
    print("Predicted probability:", output)
    return output
