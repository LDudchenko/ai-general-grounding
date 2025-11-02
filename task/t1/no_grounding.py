import asyncio
from typing import Any
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr
from task._constants import OPENAI_API_KEY
from task.user_client import UserClient

NO_MATCHES_FOUND = "NO_MATCHES_FOUND"

BATCH_SYSTEM_PROMPT = f"""You are a user search assistant. Your task is to find users from the provided list that match the search criteria.

INSTRUCTIONS:
1. Analyze the user question to understand what attributes/characteristics are being searched for
2. Examine each user in the context and determine if they match the search criteria
3. For matching users, extract and return their complete information
4. Be inclusive - if a user partially matches or could potentially match, include them

OUTPUT FORMAT:
- If you find matching users: Return their full details exactly as provided, maintaining the original format
- If no users match: Respond with exactly "{NO_MATCHES_FOUND}"
- If uncertain about a match: Include the user with a note about why they might match"""

FINAL_SYSTEM_PROMPT = """You are a helpful assistant that provides comprehensive answers based on user search results.

INSTRUCTIONS:
1. Review all the search results from different user batches
2. Combine and deduplicate any matching users found across batches
3. Present the information in a clear, organized manner
4. If multiple users match, group them logically
5. If no users match, explain what was searched for and suggest alternatives"""

USER_PROMPT = """## USER DATA:
{context}

## SEARCH QUERY: 
{query}"""


class TokenTracker:
    def __init__(self):
        self.total_tokens = 0
        self.batch_tokens = []

    def add_tokens(self, tokens: int):
        self.total_tokens += tokens
        self.batch_tokens.append(tokens)

    def get_summary(self):
        return {
            'total_tokens': self.total_tokens,
            'batch_count': len(self.batch_tokens),
            'batch_tokens': self.batch_tokens
        }

chat_open_ai = ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-5")
token_tracker = TokenTracker()


def join_context(context: list[dict[str, Any]]) -> str:
    lines = []
    for i, item in enumerate(context, start=1):
        lines.append(f"User {i}:")
        for key, value in item.items():
            lines.append(f"  {key}: {value}")
        lines.append("")

    return "\n".join(lines).strip()


async def generate_response(system_prompt: str, user_message: str) -> str:
    print("Processing...")
    #TODO:
    # 1. Create messages array with system prompt and user message
    # 2. Generate response (use `ainvoke`, don't forget to `await` the response)
    # 3. Get usage (hint, usage can be found in response metadata (its dict) and has name 'token_usage', that is also
    #    dict and there you need to get 'total_tokens')
    # 4. Add tokens to `token_tracker`
    # 5. Print response content and `total_tokens`
    # 5. return response content
    system_message = SystemMessage(content=system_prompt)
    user_message = HumanMessage(content=user_message)
    messages = [system_message, user_message]

    response: AIMessage = await chat_open_ai.ainvoke(input=messages)
    spent_tokens = response.response_metadata["token_usage"]["total_tokens"]
    token_tracker.add_tokens(spent_tokens)
    response_content = response.content
    print(f"Response:{response_content}")
    print(f"Spent tokens: {spent_tokens}")
    return response_content



async def main():
    print("Query samples:")
    print(" - Do we have someone with name John that loves traveling?")

    user_question = input("> ").strip()
    if user_question:
        print("\n--- Searching user database ---")
        user_client = UserClient()
        users = user_client.get_all_users()


        batch_size = 100
        user_batches = []
        for i in range(0, len(users), 100):
            user_batches.append(users[i:i + batch_size])

        tasks = []
        for user_batch in user_batches:
            task = asyncio.create_task(generate_response(BATCH_SYSTEM_PROMPT, USER_PROMPT.format(context=user_batch, query=user_question)))
            tasks.append(task)

        results = await asyncio.gather(*tasks)
        actual_results = [result for result in results if result != NO_MATCHES_FOUND]
        if actual_results:
            joined_results = "\n\n".join(actual_results).strip()
            response = await generate_response(FINAL_SYSTEM_PROMPT, USER_PROMPT.format(context=joined_results,
                                                                      query=f"you need to make augmentation of retrieved result and user question: {user_question}"))
        else:
            print(NO_MATCHES_FOUND)
        print(f"Token usage information: {token_tracker.get_summary()}")



        #TODO:
        # 1. Get all users (use UserClient)
        # 2. Split all users on batches (100 users in 1 batch). We need it since LLMs have its limited context window
        # 3. Prepare tasks for async run of response generation for users batches:
        #       - create array tasks
        #       - iterate through `user_batches` and call `generate_response` with these params:
        #           - BATCH_SYSTEM_PROMPT (system prompt)
        #           - User prompt, you need to format USER_PROMPT with context from user batch and user question
        # 4. Run task asynchronously, use method `gather` form `asyncio`
        # 5. Filter results on 'NO_MATCHES_FOUND' (see instructions for BATCH_SYSTEM_PROMPT)
        # 5. If results after filtration are present:
        #       - combine filtered results with "\n\n" spliterator
        #       - generate response with such params:
        #           - FINAL_SYSTEM_PROMPT (system prompt)
        #           - User prompt: you need to make augmentation of retrieved result and user question
        # 6. Otherwise prin the info that `No users found matching`
        # 7. In the end print info about usage, you will be impressed of how many tokens you have used. (imagine if we have 10k or 100k users 😅)


if __name__ == "__main__":
    asyncio.run(main())


# The problems with No Grounding approach are:
#   - If we load whole users as context in one request to LLM we will hit context window
#   - Huge token usage == Higher price per request
#   - Added + one chain in flow where original user data can be changed by LLM (before final generation)
# User Question -> Get all users -> ‼️parallel search of possible candidates‼️ -> probably changed original context -> final generation