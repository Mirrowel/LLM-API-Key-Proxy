# Repository practices

These apply to every pull request, whatever files it touches.

- The PR description states what changed, why, and how it was checked; breaking changes are called out explicitly with the migration path.
- No leftover debug code, temporary logging, commented-out blocks or scratch files that should not ship.
- New public functions, classes, commands and configuration surfaces carry the docstring or comment style the surrounding code uses.
- New dependencies are justified, pinned, and reflected in the manifest and lock files.
- New behavior has a test at the lowest tier that catches its failure; a risky change without a test says why.
- The change follows the repository's existing formatting, file layout and naming conventions; a new pattern is a finding unless the PR argues for it.
- Generated or vendored files are changed through their source or generator, not hand-edited.
