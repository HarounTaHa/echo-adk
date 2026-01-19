import sys
import uuid
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Load environment variables from .env file BEFORE importing ADK
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# Add parent directory to path to import echo_agent
sys.path.insert(0, str(Path(__file__).parent.parent))
from echo_agent.agent import root_agent

# Constants
APP_NAME = "echo_agent_app"
DEFAULT_USER_ID = "default_user"

# Initialize FastAPI app
app = FastAPI(
    title="Echo Agent API",
    description="A web service for the Echo Agent that echoes messages with a fun effect",
    version="1.0.0",
)

# Initialize in-memory session service
session_service = InMemorySessionService()

# Initialize Runner once at module level (reused for all requests)
runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service,
)

# Store for tracking active sessions (session_id -> user_id mapping)
active_sessions: dict[str, str] = {}


# Pydantic models
class ChatRequest(BaseModel):
    """Request model for chat endpoint."""
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""
    response: str
    session_id: str


class SessionInfo(BaseModel):
    """Model for session information."""
    session_id: str
    user_id: str


class NewSessionRequest(BaseModel):
    """Request model for creating a new session."""
    user_id: str | None = None


async def get_or_create_session(session_id: str | None, user_id: str) -> str:
    """Get existing session or create a new one."""
    if session_id and session_id in active_sessions:
        return session_id

    # Create new session
    new_session_id = str(uuid.uuid4())
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=new_session_id,
    )
    active_sessions[new_session_id] = user_id
    return new_session_id


async def run_agent(user_message: str, session_id: str, user_id: str) -> str:
    """Run the echo agent and return the response."""
    # Create content for the user message
    content = types.Content(
        role="user",
        parts=[types.Part(text=user_message)],
    )

    # Run the agent and collect response (using global runner)
    response_parts = []
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=content,
    ):
        if event.is_final_response():
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        response_parts.append(part.text)

    return "".join(response_parts) if response_parts else "No response from agent"


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to the Echo Agent and get a response.

    - If session_id is provided and valid, continues the conversation
    - If session_id is not provided, creates a new session
    """
    try:
        # Get or create session
        session_id = await get_or_create_session(
            request.session_id,
            DEFAULT_USER_ID
        )

        # Run the agent
        response = await run_agent(
            user_message=request.message,
            session_id=session_id,
            user_id=DEFAULT_USER_ID,
        )

        return ChatResponse(
            response=response,
            session_id=session_id,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/session/new", response_model=SessionInfo)
async def create_session(request: NewSessionRequest = NewSessionRequest()):
    """Create a new chat session."""
    user_id = request.user_id or DEFAULT_USER_ID
    session_id = str(uuid.uuid4())

    await session_service.create_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=session_id,
    )
    active_sessions[session_id] = user_id

    return SessionInfo(session_id=session_id, user_id=user_id)


@app.get("/sessions", response_model=list[SessionInfo])
async def list_sessions():
    """List all active sessions."""
    return [
        SessionInfo(session_id=sid, user_id=uid)
        for sid, uid in active_sessions.items()
    ]


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """Delete a session."""
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    del active_sessions[session_id]
    return {"message": f"Session {session_id} deleted"}


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "agent": "echo_agent"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)