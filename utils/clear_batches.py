from dotenv import load_dotenv
from google import genai
import os

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
all_batches = client.batches.list()
s = set()
total_batches = 0
for batch in all_batches:
    total_batches += 1
    print(f"Name: {batch.name}")
    print(f"State: {batch.state.name}")
    print(f"Display name: {batch.display_name}")
    print(f"Create time: {batch.create_time}")
    print(f"Start time: {batch.start_time}")
    print(f"Model: {batch.model}")
    print("-" * 50)
    s.add(batch.state.name)
print(s)
print("-" * 50)
print(f"{total_batches=}")

files = client.files.list()
file_count = 0

confirm = input("Are you sure you want to cancel and delete all batches? (y/n): ")
if confirm == "y":
    for batch in all_batches:
        client.batches.cancel(name=batch.name)
        client.batches.delete(name=batch.name)
        print(f"Cancelled and Deleted: {batch.display_name} ({batch.name})")
    for f in files:
        file_count +=1 
        client.files.delete(name=f.name)
        print(f"File {f.name} deleted")
    print(file_count)