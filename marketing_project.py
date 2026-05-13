import pandas as pd
data = {"Customer": ["A", "B", "C", "D", "E"], "Age": [22, 25, 47, 52, 46], "Purchase": [2000, 3000, 1500, 5000, 4200]}
df = pd.DataFrame(data)
print("Customer Marketing Data")
print(df)
import pandas as pd
import matplotlib.pyplot as plt
data = {"Customer": ["A", "B", "C", "D", "E"], "Age": [22, 25, 47, 52, 46], "Purchase": [2000, 3000, 1500, 5000, 4200]}
df = pd.DataFrame(data)
print("Customer Data")
print(df)
print("\nAverage Purchase:")
print(df["Purchase"].mean())
plt.bar(df["Customer"], df["Purchase"])
plt.xlabel("Customers")
plt.ylabel("Purchase Amount")
plt.title("Customer Purchase Analysis")
plt.savefig("barchart1.png")
plt.show()

import pandas as pd
import matplotlib.pyplot as plt

#Sample customer data
data = {'Customer_Name': ['Riya', 'Aman','Priya','Rahul', 'Sneha', 'Arjun'], 'Purchase_Amount': [1200, 450, 700, 300, 1500, 850]}
#Create dataframe
df =pd.DataFrame(data)
print(df)
# CUSTOMER SEGMENTATION
# Function to classify customers based on purchase amount
def segment_customer(purchase):
    if purchase >= 1000:
        return "High Value"
    elif purchase >=500:
        return "Medium Value"
    else:
        return "Low Value"
 # Create new column for customer segments
df['Customer_Segment'] = df['Purchase_Amount'].apply(segment_customer)

# Show updated dataset
print("\nCustomer_Segmentation:")
print(df[['Customer_Name', 'Purchase_Amount', 'Customer_Segment']])

# Count each customer segment
segment_count = df['Customer_Segment'].value_counts()

# Pie Chart for Customer Segments
plt.figure(figsize = (6,6))
plt.pie(segment_count, labels = segment_count.index, autopct = '%1.1f%%', startangle = 90)
plt.title("Customer Segmentation")
plt.savefig("piechart.png")
plt.show()
# Predictive Analytics
import pandas as pd
from sklearn.linear_model import LinearRegression


# Sales data
data = {'Month': [1, 2, 3, 4, 5], 'Sales': [2000, 2500, 3000, 3500, 4000]}

# Create dataframe
df = pd.DataFrame(data)

# Input and output
X = df[['Month']]
y = df['Sales']

#Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict future sales
future_month = pd.DataFrame({'Month': [6]})
prediction = model.predict(future_month)

#Display result
print("Predicted Sales for Month 6:", prediction[0])

# Machine Learning Model

from sklearn.tree import DecisionTreeClassifier
import pandas as pd

# Sample customer data
data = {'Age': [22, 25, 47, 52, 46, 56, 24, 23], 'Purchase': [0, 0, 1, 1, 1, 1, 0, 0]}

#Create dataframe
df = pd.DataFrame(data)

#Input and output
X = df[['Age']]
y = df['Purchase']

# Create model
model = DecisionTreeClassifier()

#Train model
model.fit(X, y)

#predict customer purchase behavior
new_data = pd.DataFrame([[40]], columns = ['Age'])
prediction = model.predict(new_data)

# Show result
print("Prediction for customer age 40:", prediction[0])

# Sales Forecasting
import pandas as pd
from sklearn.linear_model import LinearRegression


# Monthly sales data
data = {'Month': [1, 2, 3, 4, 5, 6], 'Sales': [1000, 1500, 2000, 2500, 3000, 3500]}

# Create dataframe
df = pd.DataFrame(data)

# input and output
X = df[['Month']]
y = df['Sales']

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Forecast future sales
future_months = pd.DataFrame({'Month': [7, 8, 9]})
forecast = model.predict(future_months)

# Display forecast
print("Sales Forecast")
for i, value in enumerate(forecast, start = 7):
    print("Month", i, ":", value)

# Marketing Dashboard

import matplotlib.pyplot as plt

# Product names
products = ['Product A', 'Product B', 'Product C', 'Product D']

# Sales values
sales = [5000, 7000, 6000, 8000]

# Create bar chart
plt.bar(products, sales)

# Titles and labels
plt.title("Marketing Dashboard")
plt.xlabel("Products")
plt.ylabel("Sales")

# Show chart
plt.savefig("barchart.png")
plt.show()

# Recommendation System
import pandas as pd
# Sample  customer purchase data
data = {'Customer': ['Riya', 'Aman', 'Sneha', 'Rahul'], 'Purchased_Product': ['Mobile', 'laptop', 'Headphones','Mobile'], 'Recommended_Product': ['Smart Watch', 'Mouse', 'Bluetooth Speaker','Power Bank']}

# Create dataframe
df = pd.DataFrame(data)

# Display recommendations
print("Customer Recommendation System")
print(df)

# Model Accuracy Evaluation
from sklearn.metrics import accuracy_score
# Actual customer responses
actual = [1, 0, 1, 1, 0, 1]

# Predicted customer responses
predicted = [1, 0, 1, 0, 0, 1]

# Calculate accuracy
accuracy = accuracy_score(actual, predicted)

# Display result
print("Model Accuracy:", accuracy)

# Data Visualization
import matplotlib.pyplot as plt

# Months
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May']
# Sales data
sales = [1200, 1800, 2500, 3000, 3500]

# Create line graph
plt.plot(months, sales, marker='o')
plt.title("Monthly Sales Analysis")
plt.xlabel("Months")
plt.ylabel("Sales")

# Show graph
plt.savefig("linechart.png")
plt.show()

# Customer Purchase Predictions
from sklearn.linear_model import LogisticRegression
import pandas as pd

# Sample customer data
data = {'Age': [22, 25, 47, 52, 46, 56, 24, 23], 'Salary': [25000, 30000, 50000, 65000, 62000, 70000, 27000, 29000], 'Purchased':[0, 0, 1, 1, 1, 1, 0, 0]}

# Create dataframe
df = pd.DataFrame(data)

# Input features
X = df[['Age', 'Salary']]

# Output
y = df['Purchased']

#Create model
model = LogisticRegression()

# Train model
model.fit(X, y)

# Predict purchase
new_customer = pd.DataFrame([[40, 50000]], columns = ['Age', 'Salary'])
prediction = model.predict(new_customer)

# Display result
print("Customer Purchase Prediction:", prediction[0])

# Business Insights Report
print("\nBusiness Insights Report")
print("----------------------------")
print("1. Sales are increasing every month.")
print("2. Customers aged between 40-55 purchase more products.")
print("3. Electronic products have higher demand.")
print("4. Predictive analytics helps forecast future sales.")
print("5. Recommendation systems improve customer engagement.")
print("6. Data visualization helps in better business decision-making")

# Conclusion
print("\nConclusion")
print("-------------")

print("This project demonstrates how data-driven marketing")
print("helps businesses make better decisions using analytics")
print("Customer segmentation, predictive analytics,")
print("machine learning, and sales forecasting")
print("improve marketing strategies and business growth.")
print("Data visualization and recommendation systems")
print("help understand customer behaviour effectively")

# Future Scope
print("\nFuture Scope")
print("---------------")

print("1. The project can be improved using real-time data.")
print("2. Advanced AI models can increase prediction accuracy.")
print("3. Cloud-based analytics systems can be integrated.")
print("4. Customer behaviour tracking can be automated.")
print("5. Chatbots and AI assistants can enhance marketing.")
print("6. Big data technologies can be used for large-scale analysis.")
