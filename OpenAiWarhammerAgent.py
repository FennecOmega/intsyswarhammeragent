import os
import time
import json
import math
import pathlib
import threading
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

import requests
import xml.etree.ElementTree as ET
from io import StringIO
from dotenv import load_dotenv

# Replace this with the OpenAI SDK you use. This example assumes the modern openai.OpenAI class.
from openai import OpenAI  # pip install openai

load_dotenv()

DEFAULT_CATALOG_URL = (
    "https://raw.githubusercontent.com/BSData/wh40k-10e/main/Imperium%20-%20Space%20Marines.cat"
)
CACHE_DIR = pathlib.Path("cache")
CACHE_DIR.mkdir(exist_ok=True)
CACHE_PATH = CACHE_DIR / "space_marine_catalog.cat"
CACHE_TTL_SECONDS = 60 * 60 * 24  # 24 hours

# ------------------------------
# Utility: retry with backoff
# ------------------------------


def retry_with_backoff(
    func,
    attempts: int = 5,
    initial_delay: float = 1.0,
    max_delay: float = 30.0,
    allowed_exceptions=(Exception,),
):
    """
    Generic retry helper that calls func repeatedly with exponential backoff.
    func should be a callable that may raise exceptions on transient failures.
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
            jitter = backoff * 0.1 * (math.sin(attempt) + 1)  # small deterministic jitter
            sleep_for = backoff + jitter
            time.sleep(sleep_for)


# ------------------------------
# Caching wrapper for catalog
# ------------------------------


@dataclass
class CatalogCache:
    url: str
    cache_path: pathlib.Path = CACHE_PATH
    ttl_seconds: int = CACHE_TTL_SECONDS

    def is_fresh(self) -> bool:
        if not self.cache_path.exists():
            return False
        mtime = self.cache_path.stat().st_mtime
        return (time.time() - mtime) < self.ttl_seconds

    def load(self) -> Optional[str]:
        if self.is_fresh():
            return self.cache_path.read_text(encoding="utf-8")
        return None

    def save(self, text: str) -> None:
        self.cache_path.write_text(text, encoding="utf-8")


# ------------------------------
# Warhammer data extraction tool
# ------------------------------


class WarhammerDataTool:
    """
    Downloads and parses the BattleScribe catalog xml for Space Marines.
    Uses local caching to avoid re-downloading each run.
    """

    def __init__(self, url: str = DEFAULT_CATALOG_URL, cache_ttl_seconds: int = CACHE_TTL_SECONDS):
        self.url = url
        self.cache = CatalogCache(url=url, ttl_seconds=cache_ttl_seconds)
        self.raw_xml = self._get_catalog_xml()
        self.tree = ET.parse(StringIO(self.raw_xml))
        self.root = self.tree.getroot()
        self.ns = {"bs": self.root.tag.split("}")[0][1:]}
        self.units = self._parse_units()

    def _download_catalog(self) -> str:
        def do_request():
            # requests with small retry built-in via our helper
            resp = requests.get(self.url, timeout=20)
            resp.raise_for_status()
            return resp.text

        text = retry_with_backoff(do_request, attempts=4, initial_delay=1.0)
        return text

    def _get_catalog_xml(self) -> str:
        cached = self.cache.load()
        if cached is not None:
            return cached

        xml_text = self._download_catalog()
        # Basic validation
        if not xml_text.strip().startswith("<"):
            raise ValueError("Downloaded content does not look like XML")
        self.cache.save(xml_text)
        return xml_text

    def _parse_units(self) -> Dict[str, Dict[str, Any]]:
        units = {}
        for entry in self.root.findall(".//bs:selectionEntry[@type='unit']", self.ns):
            name = entry.get("name")
            units[name] = {
                "points": self._get_points(entry),
                "stats": self._get_stats(entry),
                "abilities": self._get_abilities(entry),
                "keywords": self._get_keywords(entry),
                "wargear": self._get_wargear(entry),
                "composition": self._get_composition(entry),
            }
        return units

    def _get_points(self, entry) -> float:
        cost = entry.find(".//bs:cost", self.ns)
        if cost is not None:
            try:
                return float(cost.get("value", "0"))
            except Exception:
                return 0.0
        return 0.0

    def _get_stats(self, entry) -> Dict[str, str]:
        profile = entry.find(".//bs:profile[@typeName='Unit']", self.ns)
        if profile is None:
            return {}
        stats: Dict[str, str] = {}
        for char in profile.findall("bs:characteristic", self.ns):
            stats[char.get("name")] = char.text or ""
        return stats

    def _get_abilities(self, entry) -> List[Dict[str, str]]:
        abilities = []
        for rule in entry.findall(".//bs:rule", self.ns):
            description_el = rule.find("bs:description", self.ns)
            abilities.append(
                {"name": rule.get("name") or "", "description": (description_el.text or "") if description_el is not None else ""}
            )
        return abilities

    def _get_keywords(self, entry) -> List[str]:
        kws = []
        for kw in entry.findall(".//bs:categoryLink", self.ns):
            if kw.get("name"):
                kws.append(kw.get("name"))
        return kws

    def _get_wargear(self, entry) -> List[Dict[str, Any]]:
        gear = []
        for weapon in entry.findall(".//bs:selectionEntry[@type='upgrade']", self.ns):
            profile = weapon.find(".//bs:profile[@typeName='Weapon']", self.ns)
            if profile is None:
                continue
            stats = {c.get("name"): (c.text or "") for c in profile.findall("bs:characteristic", self.ns)}
            gear.append({"name": weapon.get("name") or "", "stats": stats})
        return gear

    def _get_composition(self, entry) -> str:
        m = entry.find(".//bs:constraint[@type='min']", self.ns)
        return m.get("value") if m is not None else "1"

    def get_schema(self) -> Dict[str, Any]:
        # OpenAI function-style schema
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
        total = sum(float(u.get("points", 0) or 0) for u in units)
        return {"total_points": total}


# ------------------------------
# Agent manager with streaming and retries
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
        self.messages: List[Dict[str, str]] = []  # conversation history

    def _get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [{"type": "function", "function": t.get_schema()} for t in self.tools]

    def _call_openai_stream(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        Streaming call using the current OpenAI SDK.
        Returns assistant_message with 'content' and 'tool_calls'.
        """
        assistant_message = {"role": "assistant", "content": "", "tool_calls": []}
        buffer_parts: List[str] = []

        try:
            # Use context manager for streaming
            with self.openai_client.chat.completions.stream(
                model=self.model,
                messages=messages,
                tools=self._get_tool_schemas(),
                tool_choice="auto",
                temperature=0.1
            ) as stream:

                for event in stream:
                    # Most SDKs send text as response.output_text.delta
                    if getattr(event, "type", "") == "response.output_text.delta":
                        delta = getattr(event, "delta", "")
                        if delta:
                            print(delta, end="", flush=True)
                            buffer_parts.append(delta)
                    # Capture tool calls if present
                    elif getattr(event, "type", "") == "response.tool_call":
                        tool_call = getattr(event, "tool_call", None)
                        if tool_call:
                            assistant_message.setdefault("tool_calls", []).append(tool_call)

            # Join the token pieces into final content
            assistant_message["content"] = "".join(buffer_parts)
            return assistant_message

        except Exception as e:
            print(f"\n[Error] Streaming failed: {e}. Falling back to non-streaming.")
            # fallback to normal completion
            return self._call_openai_simple(messages)

    def _call_openai_simple(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        Non-streaming fallback. Returns assistant message dict.
        """
        resp = retry_with_backoff(
            lambda: self.openai_client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self._get_tool_schemas(),
                tool_choice="auto",
                temperature=0.1
            ),
            attempts=4,
            initial_delay=1.0,
            allowed_exceptions=(Exception,),
        )
        msg = resp.choices[0].message
        assistant_message = {"role": "assistant", "content": getattr(msg, "content", ""), "tool_calls": getattr(msg, "tool_calls", []) or []}
        return assistant_message

    def ask(self, user_prompt: str, max_turns: int = 6) -> Dict[str, Any]:
        """
        Main loop that sends user prompt, handles tool calls, and returns final assistant content.
        """
        # start conversation with system + user message
        history: List[Dict[str, str]] = [{"role": "system", "content": self.system_message}]
        history.append({"role": "user", "content": user_prompt})

        turn = 0
        while turn < max_turns:
            turn += 1

            if self.streaming:
                assistant_msg = self._call_openai_stream(history)
            else:
                assistant_msg = self._call_openai_simple(history)

            # append assistant message to history
            history.append({"role": "assistant", "content": assistant_msg.get("content", "")})

            # handle tool calls
            tool_calls = assistant_msg.get("tool_calls", []) or []

            if tool_calls:
                for call in tool_calls:
                    # Check if it's a tool call object
                    if hasattr(call, "name"):
                        name = call.name
                    else:
                        name = getattr(call, "function", {}).get("name")

                    if hasattr(call, "arguments"):
                        raw_args = call.arguments or "{}"
                    else:
                        raw_args = getattr(call, "function", {}).get("arguments") or "{}"

                    # Parse JSON arguments safely
                    try:
                        parsed_args = json.loads(raw_args)
                    except Exception:
                        parsed_args = {}
                    try:
                        parsed_args = json.loads(raw_args)
                    except Exception:
                        parsed_args = {}

                    tool = self.tool_map.get(name)
                    if tool is None:
                        tool_result = {"error": f"Unknown tool {name}"}
                    else:
                        def exec_tool():
                            return tool.execute(**parsed_args)

                        tool_result = retry_with_backoff(exec_tool, attempts=self.max_tool_retries, initial_delay=0.5)

                    # add tool output to history for reasoning
                    history.append({"role": "tool", "name": name, "content": json.dumps(tool_result)})

                # continue conversation after tool output
                history.append({"role": "user", "content": "Please continue with provided tool outputs."})
                continue

            # no tool calls → final answer
            return {"final_answer": assistant_msg.get("content", ""), "history": history}

        return {"error": "Max turns reached"}


# ------------------------------
# LangGraph workflow helper
# ------------------------------


# def build_langgraph_workflow(agent_manager: AgentManager):
#     """
#     Attempt to build a LangGraph workflow wiring the agent and tools.
#     If langgraph is not installed, return a simple dict describing the workflow.
#     """
#     try:
#         import langgraph as lg  # pip install langgraph
#     except Exception:
#         # Fallback description
#         return {
#             "workflow_type": "fallback",
#             "description": "langgraph is not installed. Install with: pip install langgraph",
#             "nodes": ["get_unit_data", "calculate_points", "agent_runner"],
#         }

#     # Example using a generic API of langgraph if available
#     wf = lg.Workflow(name="warhammer_agent_workflow")

#     # Tool nodes
#     unit_node = lg.Node(name="get_unit_data", func=lambda args: WarhammerDataTool().execute(args["unit_name"]))
#     points_node = lg.Node(name="calculate_points", func=lambda args: PointsCalculatorTool().execute(args["units"]))

#     # Agent node receives user query and uses the tools
#     def agent_node_fn(inputs):
#         # inputs may contain "query" key
#         agent = agent_manager
#         result = agent.ask(inputs.get("query", ""))
#         return result

#     agent_node = lg.Node(name="agent_runner", func=agent_node_fn)

#     wf.add_node(unit_node)
#     wf.add_node(points_node)
#     wf.add_node(agent_node)

#     # Example wiring
#     wf.add_edge("agent_runner", "get_unit_data")
#     wf.add_edge("agent_runner", "calculate_points")

#     return wf


# ------------------------------
# Runner convenience
# ------------------------------


def run_warhammer_agent(user_prompt: str, streaming: bool = True):
    data_tool = WarhammerDataTool()
    points_tool = PointsCalculatorTool()
    agent = AgentManager(tools=[data_tool, points_tool], streaming=streaming)

    # Build a langgraph workflow object (or fallback description)
    # workflow = build_langgraph_workflow(agent)

    # Print some diagnostic about whether the workflow was built
    # print("Workflow:", workflow if isinstance(workflow, dict) else "langgraph workflow built")

    # Ask the question with streaming enabled by default
    result = agent.ask(user_prompt)
    return result


# ------------------------------
# Example main guard
# ------------------------------


if __name__ == "__main__":
    while True:
        user_input = input("Enter your prompt: ")
        if user_input.lower() in ["quit", "exit"]:
            break
        out = run_warhammer_agent(user_input, streaming=False)
        print("Result summary:", json.dumps(out, indent=2))