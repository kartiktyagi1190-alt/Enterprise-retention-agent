# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import re
from typing import Optional

import google.auth
from pydantic import BaseModel, Field

from google.adk.workflow import Workflow, node
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

# Setup Google Cloud project configuration if running in GCP environment
try:
    _, project_id = google.auth.default()
    os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
except Exception:
    pass

os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
if os.environ.get("GEMINI_API_KEY"):
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"
else:
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"


# 1. Create a State class
class State(BaseModel):
    customer_id: Optional[str] = None
    user_message: Optional[str] = None
    customer_tier: Optional[str] = None
    analysis: Optional[str] = None
    final_response: Optional[str] = None


# 2. Define a python tool function 'lookup_customer_data'
def lookup_customer_data(customer_id: str) -> dict:
    """Reads our local 'customers.json' file and returns the customer dictionary.

    Args:
        customer_id: The unique identifier of the customer.

    Returns:
        A dictionary containing customer profile data (e.g., name, tier).
    """
    filename = "customers.json"
    if not os.path.exists(filename):
        return {}
    try:
        with open(filename, "r") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data.get(customer_id, {})
    except Exception:
        pass
    return {}


# Helper schema for intent classification
class IntentClassification(BaseModel):
    intent: str = Field(
        description="The classified customer intent. Must be either 'standard' or 'churn_threat'."
    )


# Helper LlmAgent for intent classification
intent_classifier_agent = LlmAgent(
    name="intent_classifier_agent",
    model=Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""
    Analyze the customer message and classify their intent.
    If the customer is asking a normal/standard query (e.g., questions about services, general requests, status checks), select 'standard'.
    If the customer is threatening to cancel, close their account, request a refund, leave the service, or expressing churn, select 'churn_threat'.
    """,
    output_schema=IntentClassification,
)


# 3. Build a graph workflow with 3 nodes


# Node 1: 'classify_intent'
@node(name="classify_intent", rerun_on_resume=True)
async def classify_intent(ctx: Context, node_input: types.Content) -> Event:
    """Classifies the user message intent and extracts customer ID if present."""
    # Extract user message text safely
    user_message = ""
    if isinstance(node_input, str):
        user_message = node_input
    elif hasattr(node_input, "parts") and node_input.parts:
        user_message = "".join([p.text for p in node_input.parts if p.text])
    elif isinstance(node_input, dict) and "parts" in node_input:
        parts = node_input.get("parts", [])
        user_message = "".join([p.get("text", "") for p in parts if "text" in p])

    # Extract customer ID (e.g., VIP-123 or STD-456)
    match = re.search(r"\b[a-zA-Z0-9]+-\d+\b", user_message)
    customer_id = match.group(0) if match else None

    # Call Gemini to check the intent of the message
    classification = await ctx.run_node(
        intent_classifier_agent, node_input=user_message
    )

    intent = "standard"
    if isinstance(classification, dict):
        intent = classification.get("intent", "standard")
    elif hasattr(classification, "intent"):
        intent = getattr(classification, "intent", "standard")

    return Event(
        output=intent,
        actions=EventActions(
            state_delta={
                "user_message": user_message,
                "customer_id": customer_id,
                "analysis": intent,
            }
        ),
    )


# Node 2: 'fetch_profile'
@node(name="fetch_profile")
async def fetch_profile(ctx: Context, node_input: str) -> Event:
    """Fetches customer profile if customer ID is provided."""
    customer_id = ctx.state.get("customer_id")
    tier = "Standard"

    if customer_id:
        customer_data = lookup_customer_data(customer_id)
        if customer_data:
            tier = customer_data.get("tier", "Standard")

    return Event(
        output=tier,
        actions=EventActions(
            state_delta={
                "customer_tier": tier,
            }
        ),
    )


# Node 3: 'generate_retention_offer'
generate_retention_offer = LlmAgent(
    name="generate_retention_offer",
    model=Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""
    You are an expert customer retention agent.
    Craft a tailored retention strategy or customer response based on the following details:
    Customer Tier: {customer_tier}
    User Message: {user_message}
    Intent Analysis: {analysis}
    
    Response Guidelines:
    - If Intent Analysis is 'standard' (i.e. not a churn threat), answer the query politely and do not offer any retention incentives.
    - If Intent Analysis is 'churn_threat':
      - If Customer Tier is 'VIP', prioritize high-priority refund options, credits, premium support, or direct manager assistance.
      - If Customer Tier is 'Standard', offer discount vouchers, promo codes, or plan downgrades.
    - Maintain a polite, empathetic, and professional tone throughout.
    """,
    output_key="final_response",
)


# 4. Connect the graph workflow routing
root_agent = Workflow(
    name="retention_workflow",
    edges=[
        ("START", classify_intent),
        (classify_intent, fetch_profile),
        (fetch_profile, generate_retention_offer),
    ],
    state_schema=State,
)

app = App(
    root_agent=root_agent,
    name="app",
)
