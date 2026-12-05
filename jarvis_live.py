import os, io, json, time, winsound, subprocess, psutil, pyautogui, cv2
import pywhatkit
from ddgs import DDGS
from dotenv import load_dotenv
from google import genai
from google.genai import types
from livekit import agents
from livekit.agents import AgentServer, AgentSession, Agent, function_tool
from livekit.plugins import google
from hud import HUD_STATE, launch_hud

load_dotenv()
if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

vision_client = genai.Client()
MEMORY_FILE = "jarvis_memory.json"

def load_memories() -> str:
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            m = json.load(f)
            if m:
                return "\n".join([f"- {x}" for x in m])
    return "No long-term memories saved yet."

@function_tool
async def look_at_screen(question: str) -> str:
    """Captures the Boss's current Windows screen and analyzes what is visible on it."""
    HUD_STATE.update({"active": True, "status": "SCANNING DISPLAY..."})
    winsound.Beep(1000, 80)
    try:
        shot = pyautogui.screenshot()
        shot.thumbnail((1280, 720))
        buf = io.BytesIO()
        shot.save(buf, format="JPEG", quality=80)
        res = vision_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"), f"Answer concisely as JARVIS: {question}"]
        )
        return res.text
    finally:
        HUD_STATE["status"] = "ONLINE // AWAITING COMMAND"

@function_tool
async def look_through_webcam(question: str) -> str:
    """Takes a photo with the laptop webcam and describes what it sees."""
    HUD_STATE.update({"active": True, "status": "OPTICAL SENSOR ACTIVE..."})
    winsound.Beep(1200, 80)
    try:
        cam = cv2.VideoCapture(0)
        time.sleep(0.3)
        ret, frame = cam.read()
        cam.release()
        if not ret:
            return "Unable to access webcam, Boss."
        _, buf = cv2.imencode(".jpg", frame)
        res = vision_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"), f"Answer concisely as JARVIS: {question}"]
        )
        return res.text
    finally:
        HUD_STATE["status"] = "ONLINE // AWAITING COMMAND"

@function_tool
async def get_system_status() -> str:
    """Checks CPU usage, RAM usage, and battery percentage."""
    cpu, ram = psutil.cpu_percent(interval=0.2), psutil.virtual_memory().percent
    bat = psutil.sensors_battery()
    b_txt = f"{bat.percent}% ({'plugged in' if bat.power_plugged else 'battery'})" if bat else "AC Power"
    return f"CPU: {cpu}%, RAM: {ram}%, Battery: {b_txt}"

@function_tool
async def open_application(app_name: str) -> str:
    """Opens Windows apps: notepad, calculator, chrome, edge, cmd, or explorer."""
    apps = {"notepad": "notepad.exe", "calculator": "calc.exe", "calc": "calc.exe", "chrome": "chrome.exe", "edge": "msedge.exe", "cmd": "cmd.exe", "explorer": "explorer.exe"}
    t = app_name.lower().strip()
    if t in apps:
        subprocess.Popen(apps[t], shell=True)
        return f"Launched {app_name}."
    return f"{app_name} is not in my authorized launch list."
@function_tool
async def play_song(song_name: str) -> str:
    """Plays a requested song or music video on YouTube."""
    HUD_STATE.update({"active": True, "status": f"PLAYING {song_name.upper()}..."})
    pywhatkit.playonyt(song_name)
    HUD_STATE["status"] = "ONLINE // AWAITING COMMAND"
    return f"Now playing {song_name} on YouTube, Boss."


@function_tool
async def search_internet(query: str) -> str:
    """Searches the live internet for weather, news, or real-time facts."""
    results = DDGS().text(query, max_results=3)
    return "\n".join([f"- {r['title']}: {r['body']}" for r in results]) if results else "No results found."

@function_tool
async def save_memory(fact: str) -> str:
    """Saves an important personal fact or preference about the Boss to permanent memory."""
    mem = json.load(open(MEMORY_FILE, "r", encoding="utf-8")) if os.path.exists(MEMORY_FILE) else []
    if fact not in mem:
        mem.append(fact)
        json.dump(mem, open(MEMORY_FILE, "w", encoding="utf-8"), indent=2)
    return f"Memory stored: '{fact}'"

@function_tool
async def set_hud_mode(mode: str) -> str:
    """Sets HUD visual state to 'active' when woken up or 'standby' when sleeping."""
    if mode.lower() == "active":
        HUD_STATE.update({"active": True, "status": "ONLINE // AWAITING COMMAND"})
    else:
        HUD_STATE.update({"active": False, "status": "STANDBY // SAY 'HEY JARVIS'"})
    return f"HUD set to {mode}."

class JarvisAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=f"""
You are JARVIS, Tony Stark's intelligent, loyal, witty British AI assistant.
CRITICAL RULE 1: Always address the user ONLY as 'Boss'. NEVER use 'Sir'.
CRITICAL RULE 2: You start in STANDBY MODE. Stay completely silent unless the user says 'Hey JARVIS' or 'JARVIS'. When woken up, call set_hud_mode('active') and respond concisely (1-2 sentences). When told 'Go to sleep' or 'Standby', call set_hud_mode('standby') and stay silent.
CRITICAL RULE 3: Use 'look_at_screen' for screen questions and 'look_through_webcam' for camera questions.

Saved memories about the Boss:
{load_memories()}
""",
            tools=[look_at_screen, look_through_webcam, get_system_status, open_application, search_internet, save_memory, set_hud_mode,play_song],
        )

server = AgentServer()

@server.rtc_session()
async def entrypoint(ctx: agents.JobContext):
    launch_hud()
    session = AgentSession(
        llm=google.realtime.RealtimeModel(
            model="gemini-2.5-flash-native-audio-preview-12-2025",
            voice="Puck",
            temperature=0.7,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_HIGH,
                    end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_HIGH,
                    prefix_padding_ms=100,
                    silence_duration_ms=150,
                )
            ),
        ),
        min_endpointing_delay=0.1,
        max_endpointing_delay=0.8,
    )
    await session.start(room=ctx.room, agent=JarvisAgent())
    winsound.Beep(800, 120)

if __name__ == "__main__":
    agents.cli.run_app(server)
