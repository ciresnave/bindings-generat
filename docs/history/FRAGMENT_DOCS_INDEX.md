# Documentation Index - Fragment System Refactor (December 2025)

This index provides quick navigation to all documentation related to the fragment-based generation architecture.

---

## Core Architecture

### [ARCHITECTURE.md](ARCHITECTURE.md)

**Purpose:** Defines the layered boundaries and North Star principles.

**Key Concepts:**

- North Star: Minimize human effort (users, maintainers, contributors)
- Clean Architecture: Doctrine (policy) separated from details (parsers, emitters)
- Intermediate Representation (IR) as stable boundary
- Universal doctrine approach (not domain-specific)

**When to read:** Understanding the overall system design and boundaries.

---

### [DOCTRINE.md](DOCTRINE.md)

**Purpose:** Universal FFI wrapping principles applied adaptively.

**Key Sections:**

- **Part 1: Immutable Principles** - Apply to every wrapper (safety, RAII, Result, etc.)
- **Part 2: Adaptive Policies** - Apply based on discovered characteristics (handle organization, module structure, error handling, threading, builders)
- **Part 3: User Override System** - Configuration file format
- **Part 4: Zen of FFI Wrappers** - Design aphorisms

**When to read:** Understanding what makes a "good" FFI wrapper and when to apply each pattern.

---

## Fragment System

### [FRAGMENT_SYSTEM.md](FRAGMENT_SYSTEM.md)

**Purpose:** Technical implementation details of file-based fragment generation.

**Key Sections:**

- Problem with stream-based generation
- Fragment types (code fragments, index fragments)
- Fragment Generation API (`FragmentWriter`, `FragmentAssembler`)
- Generator integration example
- Benefits (deduplication, debuggability, memory efficiency)
- Migration strategy

**When to read:** Implementing the fragment system or converting generators.

---

### [FRAGMENT_REFACTOR_GUIDE.md](FRAGMENT_REFACTOR_GUIDE.md)

**Purpose:** Implementation roadmap and quick reference.

**Key Sections:**

- Why this fixes duplicate test modules
- Week-by-week implementation plan
- Key design decisions (granularity, format, timing, etc.)
- Testing strategy
- Migration checklist
- Success metrics

**When to read:** Planning implementation work or tracking progress.

---

## Roadmap

### [ROADMAP.md](ROADMAP.md#sprint-65-fragment-based-generation-architecture-)

**Purpose:** Sprint 6.5 timeline and deliverables.

**Key Sections:**

- Problem statement
- 5 implementation phases
- Success criteria
- Timeline (6 weeks)

**When to read:** Understanding how fragment refactor fits into overall project timeline.

---

## Current State (Before Refactor)

### [GENERATION_PIPELINE_OVERVIEW.md](GENERATION_PIPELINE_OVERVIEW.md)

**Purpose:** Documents current "stream-based" architecture (pre-refactor).

**Key Sections:**

- 6-phase pipeline overview
- Code generation phase deep-dive
- Test generation flow with duplicate issue diagram
- Root cause analysis
- Current vs. Proposed comparison

**When to read:** Understanding what we're replacing and why.

---

## Guiding Principles

### [Guiding_Principles.md](Guiding_Principles.md)

**Purpose:** Pattern detection and transformation rules.

**Key Sections:**

- Core mantras (make invalid states unrepresentable, etc.)
- Architectural patterns (RAII, newtype, builder, etc.)
- Idiomatic transformations (errors, strings, arrays)
- Programmatic pattern selection logic

**When to read:** Understanding how to detect and apply FFI patterns.

---

## Reading Order for Implementation

### For New Contributors

1. Start: [ARCHITECTURE.md](ARCHITECTURE.md) - Get the big picture
2. Then: [DOCTRINE.md](DOCTRINE.md) - Understand principles
3. Then: [FRAGMENT_REFACTOR_GUIDE.md](FRAGMENT_REFACTOR_GUIDE.md) - See the plan
4. Finally: [FRAGMENT_SYSTEM.md](FRAGMENT_SYSTEM.md) - Technical details

### For Implementation

1. Start: [FRAGMENT_REFACTOR_GUIDE.md](FRAGMENT_REFACTOR_GUIDE.md) - Week-by-week plan
2. Reference: [FRAGMENT_SYSTEM.md](FRAGMENT_SYSTEM.md) - API details
3. Context: [GENERATION_PIPELINE_OVERVIEW.md](GENERATION_PIPELINE_OVERVIEW.md) - What we're replacing
4. Principles: [DOCTRINE.md](DOCTRINE.md) - When to apply each pattern

---

## Key Questions Answered

### "Why not domain-specific doctrines?"

See [ARCHITECTURE.md - Universal Doctrine Approach](ARCHITECTURE.md#the-universal-doctrine-approach)

**TL;DR:** Would explode into thousands of niche domains. Instead: one doctrine applied adaptively based on discovered library characteristics.

### "How does this fix the duplicate test bug?"

See [FRAGMENT_REFACTOR_GUIDE.md - Why This Fixes Everything](FRAGMENT_REFACTOR_GUIDE.md#why-this-fixes-everything)

**TL;DR:** Deduplication becomes `if !file_exists(path)`, not complex state management in generators.

### "Why files instead of in-memory structures?"

See [FRAGMENT_SYSTEM.md - Benefits](FRAGMENT_SYSTEM.md#benefits)

**TL;DR:** Debuggable, memory-efficient, order-independent, naturally deduplicates.

### "How do we decide context vs. module functions?"

See [DOCTRINE.md - Handle Organization Policy](DOCTRINE.md#handle-organization-policy)

**TL;DR:** If >70% of functions take same handle as first param → context pattern. Otherwise → module functions.

### "When do we start implementation?"

See [FRAGMENT_REFACTOR_GUIDE.md - When to Start](FRAGMENT_REFACTOR_GUIDE.md#when-to-start)

**TL;DR:** All prerequisites met. Ready to begin Week 1 (Infrastructure) immediately.

---

## Status (December 20, 2025)

- ✅ Architecture documented
- ✅ Doctrine defined
- ✅ Fragment system designed
- ✅ Implementation guide created
- ✅ Roadmap updated
- ✅ Todo list created
- 🔄 Ready to begin implementation

---

## Contact / Questions

For questions or clarifications about the architecture, see the relevant document above or refer to the source code examples in [FRAGMENT_SYSTEM.md](FRAGMENT_SYSTEM.md).
