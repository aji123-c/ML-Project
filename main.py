# Import our database functions
from database import save_complaint
from database import initialize_database

# Import our ML prediction function
from ml_model import predict_category

initialize_database()

# Receive a complaint
complaint = input("Enter your complaint: ")

# Predict the category
category = predict_category(complaint)

# Save complaint in database
ticket_id = save_complaint(complaint, category)

# Display the result
print("\nCOMPLAINT SUBMITTED SUCCESSFULLY!")
print("Ticket ID:", ticket_id)
print("Predicted Category:", category)
print("Status: Pending")