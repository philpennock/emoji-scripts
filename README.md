emoji scripts
=============

[![PyPI](https://img.shields.io/pypi/v/emoji-scripts)](https://pypi.org/project/emoji-scripts/)

Tools for making or working with emojis, where emoji is used in the Slack
sense: short-code named images, up to 128x128px, intended for communication.
Not, directly, Unicode emoji code-points.

Creation of emojis, editing, uploading, syncing, whatever.

## Tools / Scripts

| Name      | Purpose                                                           |
| --------- | ----------------------------------------------------------------- |
| waveflag  | create animated emoji with a waving-in-wind effect                |
| sparkle   | add animated sparkle effects to a still or animated image         |
| apng-info | diagnostic: show the frame structure of APNG (animated PNG) files |

## Using

Depends upon the script.  If it's Python, then you should be able to use
without installing.  For instance:

```sh
uv tool run --from emoji-scripts waveflag --help
```

For an actual conversion, given an existing input file `flag-us-pa.png`:

```sh
uv tool run --from emoji-scripts waveflag \
  --fireworks --border-color=none flag-us-pa.png waving-us-pa.gif
```

Or to add sparkles to an existing image, still or animated:

```sh
uv tool run --from emoji-scripts sparkle \
  --style=shimmer bread.png sparkly-bread.gif
```

Other language ecosystems will be addressed as they arise.

For scripts, you should always be able to invoke directly from inside this
repo; each script should include sufficient metadata to let it be run
independently, without installing.

```sh
uv run --script animation/waveflag.py --help
uv run --script animation/sparkle.py --help
uv run --script diagnostics/apng_info.py --help
```

Or you can install the script globally, using the package manager of your
choice.


## Developing

### Contributions

Contributions, both human and AI-written, welcome, as long as a human takes
responsibility for any given commit: an AI might write it, but if you submit
it, you're responsible for it.

### Licensing

ISC.


### Coding Practices

I have a strong preference for Python or Go for software which needs to be
maintained, but we'll also take robust shell if it's invoking tools such as
ImageMagick and is sufficiently short (and passes shellcheck(1)).

For Python: please include PEP 723 metadata inline in the script, so that it
can be invoked without requiring that people install everything in this
collection.  But do also ensure that you have a `main()` function which can be
used as an entrypoint for when people _do_ install all these scripts.

There's an `.editorconfig` file to try to get things somewhat consistent.

I tend to use `ruff` and `ty` as LSPs when editing.  So while I might add
AI-generated code which is not 100% diagnostic-free, if I go editing then I'll
fix.  As long as you are using sensible types to have code which can be
reasoned about by those not familiar with it, this is fine for submissions.

I use `uv` and am happy to be fairly aggressive in upgrading minimum Python
versions, rather than get trapped having to support ancient Python.

If we need a task runner, it will likely be Task (<https://taskfile.dev/>).
