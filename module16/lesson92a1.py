from datetime import datetime

# Step 1: Create an empty itinerary list
itinerary = []

# Step 2: Take user input
while True:
    destination = input("Enter destination (or type 'done' to finish): ")
    if destination.lower() == "done":
        break

    start_date = input("Enter start date (YYYY-MM-DD): ")
    end_date = input("Enter end date (YYYY-MM-DD): ")

    # Convert string dates into datetime objects
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")

    # Add to itinerary
    itinerary.append({
        "destination": destination,
        "start": start,
        "end": end,
        "days": (end - start).days + 1
    })

# Step 3: Display itinerary
print("\nYour Travel Itinerary:")
total_days = 0
for trip in itinerary:
    print(f"{trip['destination']} | {trip['start'].date()} to {trip['end'].date()} | {trip['days']} days")
    total_days += trip["days"]

print(f"\nTotal Trip Duration: {total_days} days")
