import smtplib
from email.message import EmailMessage

# --- PUT YOUR INFO HERE ---
SENDER_EMAIL = "karthikrachamadugu59@gmail.com"
APP_PASSWORD = "pdlgvdfbxgopivhi"  # Use the 16-letter code without spaces
RECEIVER_EMAIL = "karthikrachamadugu59@gmail.com"
# --------------------------

def test_email():
    print("Testing email connection...")
    msg = EmailMessage()
    msg.set_content("This is a test email from your local Python script. If you see this, the app password works!")
    msg['Subject'] = "Python SMTP Test"
    msg['From'] = SENDER_EMAIL
    msg['To'] = RECEIVER_EMAIL

    try:
        # Connect to Gmail Server
        print("Connecting to smtp.gmail.com on port 465...")
        server = smtplib.SMTP_SSL('smtp.gmail.com', 465)
        
        print("Attempting to login...")
        server.login(SENDER_EMAIL, APP_PASSWORD)
        
        print("Login successful! Sending message...")
        server.send_message(msg)
        
        print("Message sent! Closing connection...")
        server.quit()
        print("SUCCESS! Check your email inbox (and spam folder).")
        
    except Exception as e:
        print("\n=== ERROR OCCURRED ===")
        print(f"Details: {e}")
        print("========================\n")

if __name__ == "__main__":
    test_email()
