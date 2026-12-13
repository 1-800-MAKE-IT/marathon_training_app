"""Jinja prompt engine with automatic prompt versioning.

Prompts are never written inline in Python. Each layer that talks to an LLM owns
a ``prompts/`` directory of Markdown + Jinja templates with YAML frontmatter, in
the style of CLAUDE.md / SKILL.md files, and renders them through
``PromptLibrary``. Every root prompt has a version number that is recorded on
each git commit, so responses and eval reports can say exactly which prompt
version produced them (``coach_system@v3``).

Modules
-------
* ``errors``       ``PromptError`` and its subclasses ``PromptFormatError``
                   (``PromptManifestError``), ``PromptNotFoundError``,
                   ``PromptRenderError``.
* ``frontmatter``  ``PromptMetadata`` and ``split_frontmatter`` (strings only).
* ``templates``    the directory layout and the ONE way template files are read
                   (``read_template``) plus the root-prompt rule
                   (``read_root_prompt``), shared by rendering and versioning so
                   whatever records also renders.
* ``library``      ``PromptLibrary`` (Jinja environment, ``render``,
                   ``list_prompts``) and ``RenderedPrompt``; re-exports the errors.
* ``versioning``   fingerprints, the ``prompt_versions.json`` manifest,
                   ``record_versions`` / ``check_versions``, directory discovery,
                   the git-hook flows ``plan_staged_versions`` /
                   ``record_staged_versions`` and the
                   ``record|check|hook|merge-hook`` CLI.
* ``git_index``    the few git commands the hook flows need (no prompt
                   knowledge).

This package re-exports nothing: import from the sub-modules explicitly.

Template format
---------------
A root prompt is ``<prompts_dir>/<name>.md.j2``::

    ---
    name: coach_system
    description: System prompt for the marathon coach ReAct agent.
    inputs: [today, canary_token]
    ---
    {% include "fragments/persona.md.j2" %}

    # Rules
    Today is {{ today }}. ...

* ``name`` is a snake_case identifier equal to the file stem.
* ``description`` says what the prompt is for.
* ``inputs`` lists every variable the template needs; ``render`` must receive
  exactly these keyword arguments (``inputs: []`` for none).
* The body is Jinja with ``StrictUndefined`` and no autoescaping.
* Files are UTF-8 (a byte-order mark is tolerated) with LF or CRLF endings.

Folder conventions
------------------
::

    <layer>/prompts/
    ├── coach_system.md.j2       root prompts: top level, frontmatter required
    ├── fragments/
    │   └── persona.md.j2        reusable pieces; frontmatter optional
    └── prompt_versions.json     generated manifest; committed, never hand-edited

Fragments are pulled in with ``{% include "fragments/<fragment>.md.j2" %}``.
Their frontmatter, if present, is stripped before inclusion. Include names must
be literal, ``/``-separated paths inside the prompts directory, and includes
must not form a cycle; otherwise recording (and therefore committing) fails.

Versioning workflow
-------------------
1. Edit any template or fragment and ``git add`` it.
2. ``git commit``. The pre-commit hook runs
   ``uv run --no-sync python -m marathon_coach.utils.prompts.versioning hook``,
   which versions the *staged* files (git's index, not the working tree):

   * every root prompt whose fingerprint changed is bumped (including prompts
     that merely include an edited fragment), new prompts start at v1 and
     deleted prompts are dropped;
   * every managed ``prompt_versions.json`` is written back to the working tree
     and staged, so the commit always carries manifests that match its
     templates;
   * an invalid staged template aborts the commit with the file and line;
     untracked drafts and unstaged edits are ignored.
3. Merges: a merge finished with ``git commit`` (after resolving conflicts)
   goes through the same hook, which then also continues ``MERGE_HEAD``'s
   numbering. An automatic merge commit is checked by the pre-merge-commit
   hook (``... versioning merge-hook``): if its manifests are stale, git stops
   with the merge in progress and ``git commit`` records the versions.
4. Until it is committed, ``PromptLibrary.render`` labels an edited prompt
   ``<name>@v<N>+dirty``; a prompt that was never recorded is
   ``<name>@unrecorded``.

Working-tree tools: ``python -m marathon_coach.utils.prompts.versioning record``
updates manifests from the files on disk, and ``... check`` lists out-of-date
prompts (exit code 1 if any). ``tests/architecture/test_prompt_versions_recorded.py``
runs the same check on the checkout, so commits made without the hook fail the
test suite.

Enabling the hooks
------------------
Run once per clone (on Linux the hook files must be executable)::

    git config core.hooksPath .githooks
"""
