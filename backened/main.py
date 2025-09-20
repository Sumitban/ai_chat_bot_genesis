import os
import google.generativeai as genai
from fastapi import FastAPI, HTTPException, Request, status, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from pymongo import MongoClient
import time
from supabase import create_client, Client
from typing import Optional, Dict
import re
from bson.objectid import ObjectId
import json

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
MONGO_URI = os.getenv("MONGO_URI")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not all([GOOGLE_API_KEY, MONGO_URI, SUPABASE_URL, SUPABASE_KEY]):
    raise ValueError("Missing one or more environment variables in .env file.")

# Configure Gemini API
genai.configure(api_key=GOOGLE_API_KEY)
model = genai.GenerativeModel('gemini-1.5-flash')

# Configure MongoDB
client_mongo: MongoClient = MongoClient(MONGO_URI)
db = client_mongo.get_database("mental_wellness_db")
conversations_collection = db.get_collection("conversations")
profiles_collection = db.get_collection("user_profiles")

# Configure Supabase
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# Initialize FastAPI app
app = FastAPI()

# Add CORS middleware
origins = ["http://127.0.0.1:8000", "null"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request body
class AuthDetails(BaseModel):
    email: str
    password: str

class TextInput(BaseModel):
    text: str
    persona: Optional[str] = "friend"
    emotion: Optional[str] = "neutral"
    conversation_id: Optional[str] = None

class MemoryInput(BaseModel):
    text: str

# Dependency to get current user from token
async def get_current_user_id(request: Request) -> str:
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid authorization header.")
    
    token = auth_header.split("Bearer ")[1]
    
    try:
        user_response = supabase.auth.get_user(token)
        if not user_response.user:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token.")
        
        return user_response.user.id
    except Exception as e:
        print(f"Auth error: {e}")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication failed.")

# New endpoints for user authentication
@app.post("/signup")
async def signup(details: AuthDetails):
    try:
        response = supabase.auth.sign_up({"email": details.email, "password": details.password})
        return {"message": "Signup successful. Please check your email for a verification link."}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/login")
async def login(details: AuthDetails):
    try:
        response = supabase.auth.sign_in_with_password({"email": details.email, "password": details.password})
        if not response.session:
            raise HTTPException(status_code=401, detail="Invalid credentials.")
        return {"token": response.session.access_token}
    except Exception as e:
        raise HTTPException(status_code=401, detail=str(e))

# New endpoint to create a new conversation
@app.post("/new_chat")
async def new_chat(user_id: str = Depends(get_current_user_id)):
    new_chat_doc = {
        "user_id": user_id,
        "title": "New Chat",
        "messages": [],
        "created_at": time.time()
    }
    result = conversations_collection.insert_one(new_chat_doc)
    return {"conversation_id": str(result.inserted_id)}

# New endpoint to get a list of all conversations for a user
@app.get("/get_conversations")
async def get_conversations(user_id: str = Depends(get_current_user_id)):
    conversations = list(conversations_collection.find({"user_id": user_id}, {"_id": 1, "title": 1}).sort("created_at", -1))
    for conv in conversations:
        conv["_id"] = str(conv["_id"])
    return conversations

# Endpoint to fetch a specific chat history
@app.get("/history/{conversation_id}")
async def get_history(conversation_id: str, user_id: str = Depends(get_current_user_id)):
    try:
        chat_history = conversations_collection.find_one({"_id": ObjectId(conversation_id), "user_id": user_id})
        if not chat_history:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        
        # Check if it's the first chat and the user hasn't been onboarded
        if len(chat_history.get("messages", [])) == 0:
            user_profile = profiles_collection.find_one({"user_id": user_id})
            if not user_profile or not user_profile.get("onboarded"):
                return {"messages": [{"text": "Hi there! I'm your mental wellness companion. To help me get to know you better, what's your name?", "sender": "bot", "emotion": "neutral", "timestamp": time.time()}]}
        
        return {"messages": chat_history.get("messages", [])}
    except Exception as e:
        print(f"Error fetching history: {e}")
        raise HTTPException(status_code=400, detail="Invalid conversation ID.")


# Endpoint to delete a chat
@app.delete("/delete_chat/{conversation_id}")
async def delete_chat(conversation_id: str, user_id: str = Depends(get_current_user_id)):
    try:
        result = conversations_collection.delete_one({"_id": ObjectId(conversation_id), "user_id": user_id})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Conversation not found or you do not have permission to delete it.")
        return {"message": "Conversation deleted successfully."}
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid conversation ID.")

# New endpoint to save user persona
@app.post("/set_persona")
async def set_persona(input: TextInput, user_id: str = Depends(get_current_user_id)):
    persona = input.persona
    profiles_collection.update_one({"user_id": user_id}, {"$set": {"persona": persona}}, upsert=True)
    return {"message": f"Persona set to {persona}."}

# New endpoint to remember user information
@app.post("/remember_info")
async def remember_info(input: MemoryInput, user_id: str = Depends(get_current_user_id)):
    try:
        result = profiles_collection.update_one(
            {"user_id": user_id},
            {"$push": {"memories": {"text": input.text, "timestamp": time.time()}}},
            upsert=True
        )
        return {"message": "I'll remember that."}
    except Exception as e:
        print(f"Memory error: {e}")
        raise HTTPException(status_code=500, detail="Failed to save memory.")

# Chat endpoint with onboarding and persona
@app.post("/chat")
async def chat_with_bot(input: TextInput, user_id: str = Depends(get_current_user_id)):
    user_text = input.text.strip()

    if not input.conversation_id:
        raise HTTPException(status_code=400, detail="Conversation ID is missing.")
    
    # Check for onboarding status
    user_profile = profiles_collection.find_one({"user_id": user_id})
    if not user_profile:
        profiles_collection.insert_one({"user_id": user_id, "onboarded": False, "persona": "friend", "memories": []})
        user_profile = profiles_collection.find_one({"user_id": user_id})

    try:
        persona = user_profile.get("persona", "friend")
        user_chat_history = conversations_collection.find_one({"_id": ObjectId(input.conversation_id), "user_id": user_id})

        # Check if it's the first message of a new conversation
        new_title = None
        if user_chat_history and not user_chat_history.get("messages"):
            if user_profile.get("onboarded") is False:
                profiles_collection.update_one({"user_id": user_id}, {"$set": {"onboarded": True}})
            title_prompt = (f"Create a very short title for a chat conversation based on the following text: '{user_text}'. "
                            "Do not use any quotes or prefaces. Just the title itself.")
            title_response = model.generate_content(title_prompt)
            new_title = title_response.text.strip()
            conversations_collection.update_one({"_id": ObjectId(input.conversation_id)}, {"$set": {"title": new_title}})
        
        memories = user_profile.get("memories", []) if user_profile else []
        memory_context = ""
        if memories:
            memory_context = "The user has told you the following information to remember:\n"
            for mem in memories:
                memory_context += f'- {mem["text"]}\n'
            memory_context += "\n"

        chat_context = ""
        if user_chat_history and user_chat_history.get("messages"):
            last_messages = user_chat_history["messages"][-5:]
            for msg in last_messages:
                chat_context += f'{msg["sender"]}: {msg["text"]}\n'
        
        prompt_prefix = (
            f"You are a mental wellness chatbot acting as the user's {persona}. "
            f"{memory_context}"
            "Analyze the emotional tone of the following text from a user, considering the chat history provided. "
            "Provide a supportive mental wellness recommendation based on the detected emotion and context. "
            "Your **entire** response **must** be in the exact format: `Emotion: [emotion_label]\nRecommendation: [your recommendation]`. "
            "Do not include any other text, prefaces, or explanations. Just the two lines. Example labels: sadness, joy, anger, fear, neutral, unknown. "
        )
        full_prompt = prompt_prefix + chat_context + f"User: {user_text}"

        response = model.generate_content(full_prompt)
        gemini_text = response.text

        match = re.search(r"Emotion: (.*)\nRecommendation: (.*)", gemini_text, re.DOTALL)
        if match:
            emotion = match.group(1).strip()
            recommendation = match.group(2).strip()
        else:
            emotion = "unknown"
            recommendation = gemini_text.strip()
            print(f"Failed to parse Gemini response: {gemini_text}")
        user_message = {"text": user_text, "sender": "user", "emotion": emotion, "timestamp": time.time()}
        bot_message = {"text": recommendation, "sender": "bot", "emotion": emotion, "timestamp": time.time()}
        conversations_collection.update_one(
            {"_id": ObjectId(input.conversation_id)},
            {"$push": {"messages": {"$each": [user_message, bot_message]}}}
        )
        
        return {
            "emotion": emotion,
            "recommendation": recommendation,
            "new_title": new_title
        }
    except Exception as e:
        print(f"Error processing request: {e}")
        raise HTTPException(status_code=500, detail="An error occurred while processing your request. Please try again.")