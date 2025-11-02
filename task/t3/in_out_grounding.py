import asyncio
import json
import re
from typing import Any, Optional

from chromadb import Settings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import SystemMessagePromptTemplate, ChatPromptTemplate, HumanMessagePromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr, BaseModel, Field
from task._constants import OPENAI_API_KEY
from task.user_client import UserClient

#TODO: Info about app:
# HOBBIES SEARCHING WIZARD
# Searches users by hobbies and provides their full info in JSON format:
#   Input: `I need people who love to go to mountains`
#   Output:
#     ```json
#       "rock climbing": [{full user info JSON},...],
#       "hiking": [{full user info JSON},...],
#       "camping": [{full user info JSON},...]
#     ```
# ---
# 1. Since we are searching hobbies that persist in `about_me` section - we need to embed only user `id` and `about_me`!
#    It will allow us to reduce context window significantly.
# 2. Pay attention that every 5 minutes in User Service will be added new users and some will be deleted. We will at the
#    'cold start' add all users for current moment to vectorstor and with each user request we will update vectorstor on
#    the retrieval step, we will remove deleted users and add new - it will also resolve the issue with consistency
#    within this 2 services and will reduce costs (we don't need on each user request load vectorstor from scratch and pay for it).
# 3. We ask LLM make NEE (Named Entity Extraction) https://cloud.google.com/discover/what-is-entity-extraction?hl=en
#    and provide response in format:
#    {
#       "{hobby}": [{user_id}, 2, 4, 100...]
#    }
#    It allows us to save significant money on generation, reduce time on generation and eliminate possible
#    hallucinations (corrupted personal info or removed some parts of PII (Personal Identifiable Information)). After
#    generation we also need to make output grounding (fetch full info about user and in the same time check that all
#    presented IDs are correct).
# 4. In response we expect JSON with grouped users by their hobbies.
# ---
# This sample is based on the real solution where one Service provides our Wizard with user request, we fetch all
# required data and then returned back to 1st Service response in JSON format.
# ---
# Useful links:
# Chroma DB: https://docs.langchain.com/oss/python/integrations/vectorstores/index#chroma
# Document#id: https://docs.langchain.com/oss/python/langchain/knowledge-base#1-documents-and-document-loaders
# Chroma DB, async add documents: https://api.python.langchain.com/en/latest/vectorstores/langchain_chroma.vectorstores.Chroma.html#langchain_chroma.vectorstores.Chroma.aadd_documents
# Chroma DB, get all records: https://api.python.langchain.com/en/latest/vectorstores/langchain_chroma.vectorstores.Chroma.html#langchain_chroma.vectorstores.Chroma.get
# Chroma DB, delete records: https://api.python.langchain.com/en/latest/vectorstores/langchain_chroma.vectorstores.Chroma.html#langchain_chroma.vectorstores.Chroma.delete
# ---
# TASK:
# Implement such application as described on the `flow.png` with adaptive vector based grounding and 'lite' version of
# output grounding (verification that such user exist and fetch full user info)

USER_PROMPT = """## USER DATA:
{context}

## SEARCH QUERY: 
{query}"""

SYSTEM_PROMPT = """
You are the HOBBIES SEARCHING WIZARD.

Your task is to extract hobby-related entities from a user query,
and return a structured JSON mapping of each detected hobby to a list of user IDs
whose "about_me" field semantically matches that hobby.

---

### INPUT
You will receive a user query describing interests or hobbies.
Example:
"I need people who love to go to mountains."

### CONTEXT
You have access to the context built from all users' `id` and `about_me` fields.

---

### OUTPUT FORMAT
Return only valid JSON, following **exactly** this structure:
```json
    {
      "hobbies": {
        "{hobby_name}": [<user_id_1>, <user_id_2>],
        "{another_hobby}": [<user_id_3>]
      }
    }
```
"""

class HobbySearchResult(BaseModel):
    """Schema for mapping hobbies to user IDs."""
    hobbies: dict[str, list[int]] = Field(
        ...,
        description="Mapping from hobby name to a list of user IDs interested in that hobby."
    )


class UserRAG:
    def __init__(self, embeddings: OpenAIEmbeddings, llm_client: ChatOpenAI):
        self.llm_client = llm_client
        self.embeddings = embeddings
        self.user_client = UserClient()
        self.collection_name = "user_about_me"
        self.persist_directory = "./chroma_store"
        self.vectorstore = None

    async def __aenter__(self):
        print("🔎 Loading all users...")
        user_client = UserClient()
        users = user_client.get_all_users()
        documents = []
        for user in users:
            documents.append(Document(page_content=await self._format_user_document(user), metadata={"id": user["id"]} ))

        self.vectorstore = await self._create_vectorstore_with_batching(documents)
        print("✅ Vectorstore is ready.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def _format_user_document(self, user: dict[str, Any]) -> str:
        allowed_fields = {"id", "about_me"}
        lines = ["User:"]

        for key, value in user.items():
            if key in allowed_fields:
                lines.append(f"  {key}: {value}")

        return "\n".join(lines).strip()

    async def _create_vectorstore_with_batching(self, documents: list[Document], batch_size: int = 100):
        document_batches = []
        for document in range(0, len(documents), batch_size):
            document_batches.append(documents[document:document + batch_size])

        vectorstore = Chroma(
            embedding_function=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
        )

        tasks = []
        for document_batch in document_batches:
            task = asyncio.create_task(vectorstore.aadd_documents(document_batch))
            tasks.append(task)

        await asyncio.gather(*tasks)

        return vectorstore

    async def _update_vectorstore(self):
        print("Checking for updates in user data...")

        all_users = self.user_client.get_all_users()
        current_user_ids = {u["id"] for u in all_users}
        stored_user_ids = self._get_vectorstore_user_ids()

        new_users = [u for u in all_users if u["id"] not in stored_user_ids]
        deleted_users = stored_user_ids - current_user_ids

        if new_users:
            new_docs = [
                Document(
                    page_content=await self._format_user_document(user),
                    metadata={"id": user["id"]}
                )
                for user in new_users
            ]
            await self.vectorstore.aadd_documents(new_docs)
            print(f"✅ Added {len(new_users)} new users to vectorstore")

        if deleted_users:
            self.vectorstore.delete(ids=[str(uid) for uid in deleted_users])
            print(f"🗑️ Removed {len(deleted_users)} users from vectorstore")


    def _get_vectorstore_user_ids(self) -> set[int]:
        data = self.vectorstore.get()
        ids = set()
        for metadata in data.get("metadatas", []):
            if metadata and "id" in metadata:
                ids.add(metadata["id"])
        return ids

    async def retrieve_context(self, query: str, k: int = 10, score: float = 0.1) -> str:
        await self._update_vectorstore()
        results = self.vectorstore.similarity_search_with_relevance_scores(query = query, k = k, score_threshold = score)
        context_parts = []
        for doc, relevance_score in results:
            print(f"[Relevance: {relevance_score:.3f}] {doc.page_content[:100]}...")
            context_parts.append(doc.page_content)

        return "\n".join(context_parts)

    def augment_prompt(self, query: str, context: str) -> str:
        return USER_PROMPT.format(context=context, query=query)

    async def generate_answer(self, augmented_prompt: str) -> HobbySearchResult:
        parser = PydanticOutputParser(pydantic_object=HobbySearchResult)

        response = await self.llm_client.ainvoke([SystemMessage(content=SYSTEM_PROMPT),
                                                  HumanMessage(content=augmented_prompt)])
        return parser.parse(response.content)

    async def output_grounding(self, hobby_search_result: HobbySearchResult) -> str:
        user_ids = set()
        for ids in hobby_search_result.hobbies.values():
            user_ids.update(ids)
        users = []
        for user_id in user_ids:
            try:
                users.append(await self.user_client.get_user(user_id))
            except Exception:
                print(f"User with id={user_id} could not be found")
        return self._join_users(users)

    def _join_users(self, context: list[dict[str, Any]]) -> str:
        lines = []
        for i, item in enumerate(context, start=1):
            lines.append(f"User {i}:")
            for key, value in item.items():
                lines.append(f"  {key}: {value}")
            lines.append("")

        return "\n".join(lines).strip()

async def main():

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small",dimensions=384)
    llm_client = ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-5")

    async with UserRAG(embeddings, llm_client) as rag:
        print("Query samples:")
        print(" - I need people who love to go to mountains")
        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ['quit', 'exit']:
                break
            context = await rag.retrieve_context(user_question)
            augmented_prompt = rag.augment_prompt(user_question, context)
            answer = await rag.generate_answer(augmented_prompt)
            print(f"LLM Answer: {answer}")
            enriched_answer = await rag.output_grounding(answer)
            print(f"Answer: {enriched_answer}")

if __name__ == "__main__":
    asyncio.run(main())
