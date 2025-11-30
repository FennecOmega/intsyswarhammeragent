import os
import time
import json
import math
import pathlib
import threading
import pickle
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

import requests
import defusedxml.ElementTree as ET  # Improved: Secure XML parsing with defusedxml
from io import StringIO
from dotenv import load_dotenv

# OpenAI SDK
from openai import OpenAI  # pip install openai

load_dotenv()

DEFAULT_CATALOG_URL = (
    "https://raw.githubusercontent.com/BSData/wh40k-10e/main/Imperium%20-%20Space%20Marines.cat"
)
CACHE_DIR = pathlib.Path("cache")
CACHE_DIR.mkdir(exist_ok=True)
CACHE_XML_PATH = CACHE_DIR / "space_marine_catalog.cat"
CACHE_PARSED_PATH = CACHE_DIR / "space_marine_units.pkl"  # Improved: Cache parsed data
CACHE_TTL_SECONDS = 60 * 60 * 24  # 24 hours

# ------------------------------
# Utility: retry with backoff
# ------------------------------

def retry_with_backoff(
    func,
    attempts: int = 5,
    initial_delay: float = 1.0,
    max_delay: float = 30.0,
    allowed_exceptions=(requests.RequestException, json.JSONDecodeError),  # Improved: Specific exceptions
):
    """
    Generic retry helper with exponential backoff and jitter.
    """
    attempt = 0
    while True:
        try:
            return func()
        except allowed_exceptions as e:
            attempt += 1
            if attempt >= attempts:
                raise
            backoff = min(max_delay, initial_delay * (2 ** (attempt - 1)))
            jitter = backoff * 0.1 * (math.sin(attempt) + 1)
            time.sleep(backoff + jitter)

# ------------------------------
# Caching wrapper
# ------------------------------

@dataclass
class CatalogCache:
    url: str
    xml_path: pathlib.Path = CACHE_XML_PATH
    parsed_path: pathlib.Path = CACHE_PARSED_PATH
    ttl_seconds: int = CACHE_TTL_SECONDS

    def is_fresh(self, path: pathlib.Path) -> bool:
        if not path.exists():
            return False
        mtime = path.stat().st_mtime
        return (time.time() - mtime) < self.ttl_seconds

    def load_xml(self) -> Optional[str]:
        if self.is_fresh(self.xml_path):
            return self.xml_path.read_text(encoding="utf-8")
        return None

    def save_xml(self, text: str) -> None:
        self.xml_path.write_text(text, encoding="utf-8")

    def load_parsed(self) -> Optional[Dict[str, Dict[str, Any]]]:
        if self.is_fresh(self.parsed_path):
            with open(self.parsed_path, 'rb') as f:
                return pickle.load(f)
        return None

    def save_parsed(self, data: Dict[str, Dict[str, Any]]) -> None:
        with open(self.parsed_path, 'wb') as f:
            pickle.dump(data, f)

# ------------------------------
# Warhammer data extraction tool
# ------------------------------

class WarhammerDataTool:
    """
    Parses BattleScribe catalog XML for Space Marines with caching.
    Uses defusedxml for security.
    """

    def __init__(self, url: str = DEFAULT_CATALOG_URL, cache_ttl_seconds: int = CACHE_TTL_SECONDS):
        self.url = url
        self.cache = CatalogCache(url=url, ttl_seconds=cache_ttl_seconds)
        self.units = self._get_parsed_units()

    def _download_catalog(self) -> str:
        def do_request():
            resp = requests.get(self.url, timeout=20)
            resp.raise_for_status()
            return resp.text

        return retry_with_backoff(do_request, attempts=4, initial_delay=1.0)

    def _get_xml(self) -> str:
        cached = self.cache.load_xml()
        if cached is not None:
            return cached

        xml_text = self._download_catalog()
        if not xml_text.strip().startswith("<"):
            raise ValueError("Downloaded content does not look like XML")
        self.cache.save_xml(xml_text)
        return xml_text

    def _parse_units(self) -> Dict[str, Dict[str, Any]]:
        raw_xml = self._get_xml()
        tree = ET.parse(StringIO(raw_xml), forbid_dtd=True, forbid_entities=True)  # Improved: Secure parse options
        root = tree.getroot()
        ns = {"bs": "http://www.battlescribe.net/schema/catalogueSchema"}  # Improved: Standard namespace

        units = {}
        for entry in root.findall(".//bs:selectionEntry[@type='unit']", ns):
            name = entry.get("name")
            if name:
                units[name] = {
                    "points": self._get_points(entry, ns),
                    "stats": self._get_stats(entry, ns),
                    "abilities": self._get_abilities(entry, ns),
                    "keywords": self._get_keywords(entry, ns),
                    "wargear": self._get_wargear(entry, ns),
                    "composition": self._get_composition(entry, ns),
                }
        return units

    def _get_parsed_units(self) -> Dict[str, Dict[str, Any]]:
        cached = self.cache.load_parsed()
        if cached is not None:
            return cached
        units = self._parse_units()
        self.cache.save_parsed(units)
        return units

    def _get_points(self, entry, ns) -> float:
        cost = entry.find(".//bs:cost[@name='pts']", ns)
        if cost is not None:
            try:
                return float(cost.get("value", "0"))
            except ValueError:
                return 0.0
        return 0.0

    def _get_stats(self, entry, ns) -> Dict[str, str]:
        profile = entry.find(".//bs:profile[@typeName='Unit']", ns)
        if profile is None:
            return {}
        return {char.get("name"): char.text or "" for char in profile.findall("bs:characteristic", ns)}

    def _get_abilities(self, entry, ns) -> List[Dict[str, str]]:
        abilities = []
        for rule in entry.findall(".//bs:rule", ns):
            desc = rule.find("bs:description", ns)
            abilities.append({"name": rule.get("name") or "", "description": desc.text or "" if desc is not None else ""})
        return abilities

    def _get_keywords(self, entry, ns) -> List[str]:
        return [kw.get("name") or "" for kw in entry.findall(".//bs:categoryLink", ns)]

    def _get_wargear(self, entry, ns) -> List[Dict[str, Any]]:
        gear = []
        for weapon in entry.findall(".//bs:selectionEntry[@type='upgrade']", ns):
            profile = weapon.find(".//bs:profile[@typeName='Weapon']", ns)
            if profile is None:
                continue
            stats = {c.get("name"): c.text or "" for c in profile.findall("bs:characteristic", ns)}
            gear.append({"name": weapon.get("name") or "", "stats": stats})
        return gear

    def _get_composition(self, entry, ns) -> str:
        m = entry.find(".//bs:constraint[@type='min']", ns)
        return m.get("value") if m is not None else "1"

    def get_schema(self) -> Dict[str, Any]:
        return {
            "name": "get_unit_data",
            "description": "Retrieve Space Marines unit data by name",
            "parameters": {
                "type": "object",
                "properties": {"unit_name": {"type": "string"}},
                "required": ["unit_name"],
            },
        }

    def execute(self, unit_name: str) -> Dict[str, Any]:
        if not isinstance(unit_name, str) or not unit_name:  # Improved: Argument validation
            return {"error": "Invalid unit_name"}
        unit = self.units.get(unit_name)
        if unit is None:
            return {"error": "Unit not found"}
        return unit

# ------------------------------
# Points calculator tool
# ------------------------------

class PointsCalculatorTool:
    def get_schema(self) -> Dict[str, Any]:
        return {
            "name": "calculate_points",
            "description": "Sum points for an army list",
            "parameters": {
                "type": "object",
                "properties": {"units": {"type": "array", "items": {"type": "object"}}},
                "required": ["units"],
            },
        }

    def execute(self, units: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not isinstance(units, list):  # Improved: Validation
            return {"error": "Invalid units list"}
        total = sum(float(u.get("points", 0) or 0) for u in units)
        return {"total_points": total}

# ------------------------------
# Agent manager
# ------------------------------

@dataclass
class AgentManager:
    tools: List[Any]
    model: str = "gpt-5.1"
    system_message: str = field(
        default_factory=lambda: (
            "You are a Warhammer 40k Space Marines army-building assistant using 10th Edition rules.\n"
            "Suggest generic Space Marines units only.\n"
            "Ensure armies have at least one Character, max three per datasheet, and stay inside point limits.\n"
            "When appropriate, call the provided tools to fetch unit data or calculate points.\n"
            "Return final suggested army as JSON when complete."
        )
    )
    openai_client: OpenAI = field(default_factory=lambda: OpenAI(api_key=os.getenv("OPENAI_API_KEY")))
    max_tool_retries: int = 3
    streaming: bool = True

    def __post_init__(self):
        self.tool_map = {t.get_schema()["name"]: t for t in self.tools}
        self.messages: List[Dict[str, Any]] = []  # Improved: Any for flexibility

    def _get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [{"type": "function", "function": t.get_schema()} for t in self.tools]

    def _call_openai_stream(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Streaming call with proper delta handling for text and parallel tool calls.
        """
        response = self.openai_client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=self._get_tool_schemas(),
            tool_choice="auto",
            temperature=0.1,
            stream=True
        )

        content = ""
        tool_calls = []  # List of dicts for accumulated tool calls
        for chunk in response:
            delta = chunk.choices[0].delta
            if delta.content is not None:
                content += delta.content
                print(delta.content, end="", flush=True)
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    index = tc_delta.index
                    if len(tool_calls) <= index:
                        tool_calls.append({"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc_delta.id:
                        tool_calls[index]["id"] += tc_delta.id
                    if tc_delta.type:
                        tool_calls[index]["type"] = tc_delta.type
                    if tc_delta.function.name:
                        tool_calls[index]["function"]["name"] += tc_delta.function.name
                    if tc_delta.function.arguments:
                        tool_calls[index]["function"]["arguments"] += tc_delta.function.arguments

        return {"role": "assistant", "content": content, "tool_calls": tool_calls}

    def _call_openai_simple(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        resp = retry_with_backoff(
            lambda: self.openai_client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self._get_tool_schemas(),
                tool_choice="auto",
                temperature=0.1
            ),
            attempts=4,
            initial_delay=1.0
        )
        msg = resp.choices[0].message
        return {"role": "assistant", "content": msg.content or "", "tool_calls": msg.tool_calls or []}

    def ask(self, user_prompt: str, max_turns: int = 6) -> Dict[str, Any]:
        history: List[Dict[str, Any]] = [{"role": "system", "content": self.system_message}]
        history.append({"role": "user", "content": user_prompt})

        turn = 0
        while turn < max_turns:
            turn += 1

            if self.streaming:
                assistant_msg = self._call_openai_stream(history)
            else:
                assistant_msg = self._call_openai_simple(history)

            history.append(assistant_msg)

            tool_calls = assistant_msg.get("tool_calls", [])
            if tool_calls:
                for call in tool_calls:
                    name = call["function"]["name"]
                    raw_args = call["function"]["arguments"]
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {}  # Fallback
                        print(f"Warning: Invalid JSON args for {name}")

                    tool = self.tool_map.get(name)
                    if tool is None:
                        tool_result = {"error": f"Unknown tool {name}"}
                    else:
                        def exec_tool():
                            return tool.execute(**parsed_args)

                        tool_result = retry_with_backoff(exec_tool, attempts=self.max_tool_retries, initial_delay=0.5)

                    history.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content": json.dumps(tool_result)})

                history.append({"role": "user", "content": "Continue with tool outputs."})
                continue

            return {"final_answer": assistant_msg.get("content", ""), "history": history}

        return {"error": "Max turns reached"}

# ------------------------------
# Runner
# ------------------------------

def run_warhammer_agent(user_prompt: str, streaming: bool = True):
    data_tool = WarhammerDataTool()
    points_tool = PointsCalculatorTool()
    agent = AgentManager(tools=[data_tool, points_tool], streaming=streaming)
    return agent.ask(user_prompt)

# ------------------------------
# Example main and tests
# ------------------------------

if __name__ == "__main__":
    while True:
        user_input = input("Enter your prompt (or 'quit'): ")
        if user_input.lower() in ["quit", "exit"]:
            break
        out = run_warhammer_agent(user_input, streaming=True)
        print("Result:", json.dumps(out, indent=2))

# For testing: Add pytest in a separate file, e.g., test_agent.py
# Example test:
# def test_parsing():
#     tool = WarhammerDataTool()
#     assert "Intercessor Squad" in tool.units  # Assuming data has this