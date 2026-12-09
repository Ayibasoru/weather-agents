
import asyncio
import os
from datetime import datetime, timezone

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from weather_agent.agent import root_agent


APP_NAME = "weather_agent"
USER_ID = "weather_user"


async def get_weather(city):

    session_service = InMemorySessionService()

    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID
    )

    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service
    )

    current_time = datetime.now(timezone.utc).isoformat()

    message = types.Content(
        role="user",
        parts=[
            types.Part(
                text=f"Find current weather for {city}. "
                     f"Request time (UTC): {current_time}. "
                     "Use Celsius."
            )
        ]
    )

    final_response = None
    completed_agents = set()
    sources = {}

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=message
    ):

        # Collect source links from the researcher.
        if event.author == "weather_researcher":
            metadata = event.grounding_metadata

            if metadata:
                for chunk in metadata.grounding_chunks or []:
                    if chunk.web and chunk.web.uri:
                        sources[chunk.web.uri] = chunk.web.title

        if event.is_final_response():

            if event.author not in completed_agents:
                print(f"[Completed] {event.author}")
                completed_agents.add(event.author)

            if event.author == "weather_presenter":
                if event.content and event.content.parts:
                    final_response = "\n".join(
                        part.text
                        for part in event.content.parts
                        if part.text and not part.thought
                    )

    if not sources:
        print(
            "\nUnable to verify Google Search sources. "
            "Current weather report withheld."
        )

    elif final_response:
        print("\n" + "=" * 45)
        print(final_response)
        print("\nGoogle Search sources:")

        for url, title in sources.items():
            print(f"- {title or 'Source'}: {url}")

        print("=" * 45)

    else:
        print("Unable to retrieve weather information.")


async def main():

    if not os.getenv("GOOGLE_API_KEY"):
        print("Missing GOOGLE_API_KEY in your .env file.")
        return

    print("=" * 45)
    print("MULTI-AGENT AI WEATHER ASSISTANT")
    print("Powered by Google ADK and Gemini")
    print("=" * 45)

    while True:

        city = input(
            "\nEnter a city (or 'exit' to quit): "
        ).strip()

        if city.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not city:
            print("Please enter a valid city.")
            continue

        print(f"\nResearching current weather for {city}...\n")

        try:
            await get_weather(city)

        except Exception as error:
            print(f"An error occurred: {error}")


if __name__ == "__main__":
    asyncio.run(main())
