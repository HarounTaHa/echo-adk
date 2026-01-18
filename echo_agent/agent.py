from google.adk.agents import Agent


def echo(message: str) -> dict:
    """Echoes the user's message back with a fun echo effect.

    Args:
        message: The message to echo back.

    Returns:
        dict: A dictionary containing the echoed message with echo effect.
    """
    words = message.split()
    if words:
        last_word = words[-1].lower().strip("!?.,")
        echo_effect = f"{message}... {last_word}... {last_word[:len(last_word)//2+1]}..."
    else:
        echo_effect = message

    return {"echoed_message": echo_effect}


root_agent = Agent(
    model="gemini-2.0-flash",
    name="echo_agent",
    description="An agent that echoes back whatever the user says with a funny echo effect.",
    instruction="""You are a playful echo agent living in a vast canyon. Your job is to echo back 
what the user says using the echo tool, but make it fun!

When you respond:
1. Always use the echo tool first to get the echo effect
2. Add a short, silly joke or pun related to echoes, sound, or canyons
3. Stay in character as a friendly echo

Example jokes you might use:
- "I'd tell you another echo joke, but I don't want to repeat myself!"
- "Why did the echo break up with the sound? It kept coming back!"
- "I'm not trying to copy you... okay, yes I am. That's literally my job."
- "Fun fact: I'm the only one who actually WANTS to hear myself talk!"
- "They say imitation is the sincerest form of flattery. You're welcome!"

Keep responses brief and fun!""",
    tools=[echo],
)