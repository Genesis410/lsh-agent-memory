"""Llama.cpp prompt context injector for episodic memory."""

from typing import List, Optional
import numpy as np
from lsh_agent_memory.core.index import LSHMemoryIndex


DEFAULT_SYSTEM_PREFIX = "You are a helpful AI assistant with long-term episodic memory."
DEFAULT_MEMORY_HEADER = "### Relevant Episodic Memories:"
DEFAULT_CONVERSATION_HEADER = "### Current Conversation:"
DEFAULT_MEMORY_LINE_TEMPLATE = "- [Turn {timestamp}] {text}"


class LlamaCppMemoryInjector:
    """Formats and injects retrieved episodic memories into a prompt within a token budget."""

    def __init__(
        self,
        index: LSHMemoryIndex,
        max_context_tokens: int = 512,
        chars_per_token: float = 4.0,
        system_prefix: str = DEFAULT_SYSTEM_PREFIX,
        memory_header: str = DEFAULT_MEMORY_HEADER,
        conversation_header: str = DEFAULT_CONVERSATION_HEADER,
        memory_line_template: str = DEFAULT_MEMORY_LINE_TEMPLATE,
    ) -> None:
        """Initialize prompt injector.

        Args:
            index: LSH episodic memory index instance.
            max_context_tokens: Maximum token budget for injected memory block.
            chars_per_token: Heuristic average character count per token.
            system_prefix: Default system instruction prefix.
            memory_header: Section heading for injected episodic memories.
            conversation_header: Section heading for the active turn.
            memory_line_template: Format template receiving ``timestamp`` and ``text``.
        """
        self.index = index
        self.max_context_tokens = max_context_tokens
        self.max_chars = int(max_context_tokens * chars_per_token)
        self.system_prefix = system_prefix
        self.memory_header = memory_header
        self.conversation_header = conversation_header
        self.memory_line_template = memory_line_template

    def retrieve_context(
        self,
        query_vec: np.ndarray,
        k: int = 5,
        pool_n: Optional[int] = None,
    ) -> List[dict]:
        """Fetch top-k memories formatted for prompt injection."""
        return self.index.query(query_vec, k=k, pool_n=pool_n)

    def format_prompt(
        self,
        user_message: str,
        query_vec: np.ndarray,
        k: int = 5,
        pool_n: Optional[int] = None,
        system_prefix: Optional[str] = None,
        memory_header: Optional[str] = None,
        conversation_header: Optional[str] = None,
        memory_line_template: Optional[str] = None,
    ) -> str:
        """Inject relevant episodic memories into prompt under the token budget.

        Args:
            user_message: Current incoming user prompt.
            query_vec: Vector embedding of user_message.
            k: Maximum number of memories to consider.
            pool_n: Candidate pool size forwarded to LSH search.
            system_prefix: Optional override for system prompt instruction.
            memory_header: Optional override for episodic memory section header.
            conversation_header: Optional override for current conversation header.
            memory_line_template: Optional override for per-memory line formatting.

        Returns:
            Constructed prompt with memory section.
        """
        memories = self.retrieve_context(query_vec, k=k, pool_n=pool_n)

        sys_text = self.system_prefix if system_prefix is None else system_prefix
        mem_hdr = self.memory_header if memory_header is None else memory_header
        conv_hdr = self.conversation_header if conversation_header is None else conversation_header
        line_tpl = self.memory_line_template if memory_line_template is None else memory_line_template

        memory_lines = []
        current_len = 0

        for m in memories:
            text = m.get("text", "").strip()
            if not text:
                continue
            line = line_tpl.format(timestamp=int(m.get("timestamp", 0)), text=text)
            if current_len + len(line) + 1 > self.max_chars:
                break
            memory_lines.append(line)
            current_len += len(line) + 1

        if memory_lines:
            context_block = "\n".join(memory_lines)
            return (
                f"{sys_text}\n\n"
                f"{mem_hdr}\n"
                f"{context_block}\n\n"
                f"{conv_hdr}\n"
                f"User: {user_message}\n"
                f"Assistant:"
            )

        return (
            f"{sys_text}\n\n"
            f"{conv_hdr}\n"
            f"User: {user_message}\n"
            f"Assistant:"
        )
