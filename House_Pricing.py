import os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

current_dir = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(current_dir, 'train.csv')
test_path = os.path.join(current_dir, 'test.csv')

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

missing_data = train_df.isnull().sum()
missing_data = missing_data[missing_data > 0 ].sort_values(ascending=False)

#Create a dataset and target variable
train_X = train_df.drop(['Id', 'SalePrice'], axis=1)
train_y = train_df['SalePrice']
test_X = test_df.drop(['Id'], axis=1)

#Setting the data types and handling missing values
numeric_columns = train_X.select_dtypes(include = ['int64', 'float64']).columns
categorical_columns = train_X.select_dtypes(include=['object']).columns

#Fill missing values in numeric columns with the mean and convert categorical columns to string type
for column in numeric_columns:
    train_X[column] = train_X[column].fillna(train_X[column].mean())
    test_X[column] = test_X[column].fillna(test_X[column].mean())

for column in categorical_columns:
    train_X[column] = train_X[column].astype(str)
    test_X[column] = test_X[column].astype(str)

# Convert categorical variables to numeric using label encoding
for column in categorical_columns:
    train_X[column] = train_X[column].astype('category').cat.codes
    test_X[column] = test_X[column].astype('category').cat.codes

# Train a Random Forest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(train_X, train_y)

# Predict on the test set
predictions = model.predict(test_X)
print("Predictions Completed.")
print(f"Generated {len(predictions)} house price predictions!") 

submission = pd.DataFrame({
    'Id': test_df['Id'],
    'SalePrice': predictions
})

submission.to_csv('submission.csv', index=False)
submission_file_path = os.path.join(current_dir, 'submission.csv')
print(f"Submission file saved to: {submission_file_path}")