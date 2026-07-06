import asyncio
from app.agent import root_agent
from google.adk.runners import InMemoryRunner
from google.genai import types

async def main():
    print("[START] Initializing Local Agent Smoke Test...")
    
    # Define our test case matching customer c_001 (Arjun Sharma)
    inputs = {
        "user_message": "My customer ID is c_001. I want to cancel my account because the pricing is too high.",
        "customer_id": "c_001",
        "customer_tier": None,
        "analysis": None,
        "final_response": None
    }
    
    print(f"\n[INPUT] Message: '{inputs['user_message']}'")
    print("[RUNNING] Running agent graph nodes...")
    
    try:
        # Initialize the InMemoryRunner with root_agent Workflow
        runner = InMemoryRunner(agent=root_agent)
        
        # Create session with the initial state keys
        await runner.session_service.create_session(
            app_name="InMemoryRunner",
            user_id="test_user",
            session_id="test_session",
            state={
                "customer_id": inputs["customer_id"],
                "customer_tier": inputs["customer_tier"],
                "analysis": inputs["analysis"],
                "final_response": inputs["final_response"],
            }
        )
        
        # Prepare the user message Content object
        message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=inputs["user_message"])]
        )
        
        # Execute the workflow using run_async
        async for _ in runner.run_async(
            user_id="test_user",
            session_id="test_session",
            new_message=message,
        ):
            # We can optionally print events or just consume the generator
            pass
            
        # Get the final session state containing the updated variables
        updated_session = await runner.session_service.get_session(
            app_name="InMemoryRunner",
            user_id="test_user",
            session_id="test_session",
        )
        result = updated_session.state
        
        print("\n[SUCCESS] Graph Execution Complete!")
        print("="*50)
        print(f"[TIER] Identified Customer Tier: {result.get('customer_tier')}")
        print(f"[ANALYSIS] Agent Analysis: {result.get('analysis')}")
        print(f"[OFFER] Final Tailored Offer:\n\n{result.get('final_response')}")
        print("="*50)
        
    except Exception as e:
        print(f"\n[ERROR] Execution Error: {e}")
        print("Let's debug this together if it happens!")

if __name__ == "__main__":
    asyncio.run(main())