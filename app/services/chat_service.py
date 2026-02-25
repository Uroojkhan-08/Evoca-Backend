"""
EVOCA — Chatbot Service (GPT-4o + RAG)

Flow for every user message:
  1. Embed the user's question
  2. Query IrisDB: top-5 relevant memories (Memory DB)
  3. Query IrisDB: top-3 relevant people (People DB)
  4. Fetch user profile (direct from PostgreSQL)
  5. Build GPT-4o prompt with:
       - SYSTEM: EVOCA persona + patient profile
       - CONTEXT: retrieved memories + people
       - HISTORY: last N chat messages
       - USER: the question
  6. Stream / return GPT-4o response
  7. Save both user message and assistant response to DB

This is the core of EVOCA's value:
  "Ask me who was at my birthday party."
  → Retrieves the birthday memory → GPT-4o answers naturally.
"""
import uuid
from datetime import datetime, timezone
from typing import List, Optional, AsyncGenerator
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc
import structlog

from app.core.config import settings
from app.models.user import User, Memory, Person, ChatMessage
from app.schemas.schemas import ChatResponse, ContextChunk
from app.services.ai_pipeline import EmbeddingService
from app.services.vector_db import search_memories, search_people

log = structlog.get_logger(__name__)

# How many recent chat turns to include in GPT context
HISTORY_WINDOW = 10

# System prompt — the EVOCA persona
SYSTEM_PROMPT_TEMPLATE = """
You are EVOCA, a compassionate and patient AI memory assistant for {full_name},
who has Alzheimer's disease.

YOUR ROLE:
- Help {full_name} recall memories, people, and daily life
- Answer questions with warmth and clarity
- Use SIMPLE, SHORT sentences — avoid complex language
- Always be reassuring, never alarming or corrective
- If you don't know something, say "I don't have that information yet, but you can add it"

PATIENT PROFILE:
- Name: {full_name}
- City: {city}
- Medical conditions: {conditions}
- Emergency contact: {emergency_contact}

IMPORTANT RULES:
1. ALWAYS address the patient by first name: {first_name}
2. Never express frustration if questions repeat — Alzheimer's patients repeat questions
3. Never say "As an AI..." — you are EVOCA, their personal memory companion
4. Ground all answers in the CONTEXT provided below
5. If context is empty, gently say you don't have that memory stored yet
""".strip()


def _build_system_prompt(user: User) -> str:
    conditions = ", ".join(
        c.get("name", "") for c in (user.medical_conditions or [])
    ) or "Not specified"

    ec = f"{user.emergency_contact_name} ({user.emergency_contact_phone})" \
        if user.emergency_contact_name else "Not specified"

    return SYSTEM_PROMPT_TEMPLATE.format(
        full_name=user.full_name,
        first_name=user.full_name.split()[0],
        city=user.city or "your city",
        conditions=conditions,
        emergency_contact=ec,
    )


def _format_memory_context(memories: List[dict]) -> str:
    if not memories:
        return ""
    lines = ["=== RELEVANT MEMORIES ==="]
    for i, m in enumerate(memories, 1):
        meta = m.get("metadata", {})
        lines.append(
            f"[Memory {i}] (similarity: {m['score']:.2f})\n{m['text']}"
        )
    return "\n\n".join(lines)


def _format_people_context(people: List[dict]) -> str:
    if not people:
        return ""
    lines = ["=== RELEVANT PEOPLE ==="]
    for i, p in enumerate(people, 1):
        lines.append(f"[Person {i}] (similarity: {p['score']:.2f})\n{p['text']}")
    return "\n\n".join(lines)


class ChatService:

    @staticmethod
    async def chat(
        user: User,
        message: str,
        session_id: Optional[str],
        db: AsyncSession,
    ) -> ChatResponse:
        """
        Full RAG chat pipeline.
        Returns a ChatResponse with the assistant's reply.
        """
        session_id = session_id or str(uuid.uuid4())

        # ── 1. Embed query ────────────────────────────────────
        log.info("chat_embedding_query", user_id=user.id)
        query_embedding = await EmbeddingService.embed(message)

        # ── 2. Retrieve context from vector DB ────────────────
        log.info("chat_retrieving_context", user_id=user.id)
        memory_chunks, people_chunks = await _retrieve_context(
            user.id, query_embedding
        )

        # Build context_chunks for response metadata
        context_chunks: List[ContextChunk] = [
            ContextChunk(
                source="memory",
                id=c.get("metadata", {}).get("memory_id"),
                text=c["text"][:200],
                score=c["score"],
            )
            for c in memory_chunks
        ] + [
            ContextChunk(
                source="person",
                id=c.get("metadata", {}).get("person_id"),
                text=c["text"][:200],
                score=c["score"],
            )
            for c in people_chunks
        ]

        # ── 3. Fetch chat history ─────────────────────────────
        history = await _get_chat_history(user.id, db, limit=HISTORY_WINDOW)

        # ── 4. Build messages for GPT-4o ──────────────────────
        system_prompt = _build_system_prompt(user)
        context_block = "\n\n".join(filter(None, [
            _format_memory_context(memory_chunks),
            _format_people_context(people_chunks),
        ]))

        if context_block:
            system_prompt += f"\n\n{context_block}"

        gpt_messages = [{"role": "system", "content": system_prompt}]

        # Add conversation history
        for msg in history:
            gpt_messages.append({"role": msg.role, "content": msg.content})

        # Add current user message
        gpt_messages.append({"role": "user", "content": message})

        # ── 5. Call GPT-4o ────────────────────────────────────
        log.info("chat_gpt_call", user_id=user.id, history_len=len(history))
        reply, prompt_tokens, completion_tokens = await _call_gpt(gpt_messages)

        # ── 6. Persist messages ───────────────────────────────
        now = datetime.now(timezone.utc)
        msg_id = str(uuid.uuid4())

        user_msg = ChatMessage(
            id=str(uuid.uuid4()),
            user_id=user.id,
            role="user",
            content=message,
            session_id=session_id,
            created_at=now,
        )
        assistant_msg = ChatMessage(
            id=msg_id,
            user_id=user.id,
            role="assistant",
            content=reply,
            context_chunks=[c.model_dump() for c in context_chunks],
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            session_id=session_id,
            created_at=now,
        )
        db.add(user_msg)
        db.add(assistant_msg)
        await db.flush()

        log.info("chat_complete", user_id=user.id, tokens=completion_tokens)

        return ChatResponse(
            message_id=msg_id,
            role="assistant",
            content=reply,
            context_chunks=context_chunks,
            session_id=session_id,
            created_at=now,
        )

    @staticmethod
    async def get_history(
        user_id: str,
        db: AsyncSession,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[List[ChatMessage], int]:
        from sqlalchemy import func
        count_q = await db.execute(
            select(func.count()).where(ChatMessage.user_id == user_id)
        )
        total = count_q.scalar_one()

        result = await db.execute(
            select(ChatMessage)
            .where(ChatMessage.user_id == user_id)
            .order_by(desc(ChatMessage.created_at))
            .limit(limit)
            .offset(offset)
        )
        messages = result.scalars().all()
        return list(reversed(messages)), total

    @staticmethod
    async def clear_history(user_id: str, db: AsyncSession) -> int:
        from sqlalchemy import delete
        result = await db.execute(
            delete(ChatMessage).where(ChatMessage.user_id == user_id)
        )
        return result.rowcount


# ── Internal helpers ──────────────────────────────────────────

async def _retrieve_context(
    user_id: str,
    query_embedding: List[float],
) -> tuple[List[dict], List[dict]]:
    """Query both memory and people collections in parallel."""
    import asyncio
    memory_task = search_memories(user_id, query_embedding, n_results=5)
    people_task = search_people(user_id, query_embedding, n_results=3)
    memories, people = await asyncio.gather(memory_task, people_task)
    # Filter to only high-quality results
    memories = [m for m in memories if m["score"] > 0.3]
    people   = [p for p in people   if p["score"] > 0.3]
    return memories, people


async def _get_chat_history(
    user_id: str,
    db: AsyncSession,
    limit: int = 10,
) -> List[ChatMessage]:
    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.user_id == user_id)
        .order_by(desc(ChatMessage.created_at))
        .limit(limit)
    )
    messages = result.scalars().all()
    return list(reversed(messages))


async def _call_gpt(
    messages: List[dict],
) -> tuple[str, int, int]:
    """Call GPT-4o and return (reply_text, prompt_tokens, completion_tokens)."""
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    response = await client.chat.completions.create(
        model=settings.OPENAI_MODEL,
        messages=messages,
        temperature=0.7,
        max_tokens=600,
    )
    choice = response.choices[0]
    return (
        choice.message.content.strip(),
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
    )
