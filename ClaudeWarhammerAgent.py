import requests
import xml.etree.ElementTree as ET
from io import StringIO
import os
from dotenv import load_dotenv
import anthropic
import json

load_dotenv()

class WarhammerDataTool:
    def __init__(self, url='https://raw.githubusercontent.com/BSData/wh40k-10e/main/Imperium%20-%20Space%20Marines.cat'):
        response = requests.get(url)
        self.tree = ET.parse(StringIO(response.text))
        self.root = self.tree.getroot()
        self.units = self._parse_units()

    def _parse_units(self):
        units = {}
        ns = {'bs': self.root.tag.split('}')[0][1:]}  # Namespace from root
        for entry in self.root.findall(".//bs:selectionEntry[@type='unit']", ns):
            name = entry.get('name')
            units[name] = {
                'points': self._get_points(entry, ns),
                'stats': self._get_stats(entry, ns),
                'abilities': self._get_abilities(entry, ns),
                'keywords': self._get_keywords(entry, ns),
                'wargear': self._get_wargear(entry, ns),
                'composition': self._get_composition(entry, ns)
            }
        return units

    def _get_points(self, entry, ns):
        # Extract base points from costs
        cost = entry.find(".//bs:cost", ns)
        return float(cost.get('value')) if cost is not None else 0

    def _get_stats(self, entry, ns):
        # Extract profiles like M, T, Sv, etc. from profile elements
        profile = entry.find(".//bs:profile[@typeName='Unit']", ns)
        if profile is None:
            return {}
        stats = {}
        for char in profile.findall("bs:characteristic", ns):
            name = char.get('name')
            value = char.text
            stats[name] = value
        return stats

    def _get_abilities(self, entry, ns):
        # Extract rules and descriptions
        abilities = []
        for rule in entry.findall(".//bs:rule", ns):
            abilities.append({'name': rule.get('name'), 'description': rule.find("bs:description", ns).text})
        return abilities

    def _get_keywords(self, entry, ns):
        # Extract keywords
        keywords = []
        for kw in entry.findall(".//bs:categoryLink", ns):
            keywords.append(kw.get('name'))
        return keywords

    def _get_wargear(self, entry, ns):
        # Extract weapons and options with profiles
        wargear = []
        for weapon in entry.findall(".//bs:selectionEntry[@type='upgrade']", ns):
            profile = weapon.find(".//bs:profile[@typeName='Weapon']", ns)
            if profile is None:
                continue
            stats = {char.get('name'): char.text for char in profile.findall("bs:characteristic", ns)}
            wargear.append({'name': weapon.get('name'), 'stats': stats})
        return wargear

    def _get_composition(self, entry, ns):
        # Extract model counts
        models = entry.find(".//bs:constraint[@type='min']", ns)
        return models.get('value') if models is not None else '1'

    def get_schema(self):
        return {
            "name": "get_unit_data",
            "description": "Retrieve Space Marines unit data by name",
            "input_schema": {
                "type": "object",
                "properties": {"unit_name": {"type": "string"}},
                "required": ["unit_name"]
            }
        }

    def execute(self, unit_name):
        unit = self.units.get(unit_name)
        if unit is None:
            return {"error": "Unit not found"}
        return unit

class PointsCalculatorTool:
    def get_schema(self):
        return {
            "name": "calculate_points",
            "description": "Sum points for an army list",
            "input_schema": {
                "type": "object",
                "properties": {"units": {"type": "array", "items": {"type": "object"}}},
                "required": ["units"]
            }
        }

    def execute(self, units):
        total = sum(unit.get('points', 0) for unit in units)
        return {"total_points": total}

class WarhammerAgent:
    def __init__(self, tools):
        self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.model = "claude-3-5-sonnet-20240620"
        self.system_message = """
        You are a Warhammer 40k Space Marines army-building assistant using 10th Edition rules. Suggest generic Space Marines units only. Ensure armies have at least one Character, max three per datasheet, and fit point limits. Use tools to access data and calculate points.
        """
        self.messages = []
        self.tools = tools
        self.tool_map = {tool.get_schema()["name"]: tool for tool in tools}

    def _get_tool_schemas(self):
        return [tool.get_schema() for tool in self.tools]

    def chat(self, message):
        self.messages.append({"role": "user", "content": message})
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=self.system_message,
            tools=self._get_tool_schemas(),
            messages=self.messages,
            temperature=0.1,
        )
        self.messages.append({"role": "assistant", "content": response.content})
        return response

def run_warhammer_agent(user_input, max_turns=5):
    data_tool = WarhammerDataTool()
    points_tool = PointsCalculatorTool()
    agent = WarhammerAgent(tools=[data_tool, points_tool])
    i = 0
    current_input = user_input

    while i < max_turns:
        i += 1
        response = agent.chat(current_input)
        print(f"Agent: {response.content[0].text}")

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    tool = agent.tool_map[block.name]
                    result = tool.execute(**block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result)
                    })
            current_input = tool_results
        else:
            return response.content[0].text

    return "Max turns reached."

# Example run
run_warhammer_agent("Suggest a 1000-point generic Space Marines army focused on infantry.")