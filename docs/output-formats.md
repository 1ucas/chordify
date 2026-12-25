# Output Formats

## Default (Lyrics + Chords)

```
Song Title
==========

[Intro]
| G  D | Em  C |  (x2)

G             D
First line of the song
       Em                 C
with a chord over the word where it changes
a line without a chord keeps the last one
G            D        Em  C
And this one ends early

[Instrumental]
| G | D | Em | C |

[Outro]
| G  D | Em  C |
```

- A chord is written where it changes. A held chord is repeated only at the start
  of a new section.
- Chords after the last word fall between that line and the next.
- Passages of six seconds or more without lyrics are written in bars, one cell
  per bar. `(x2)` means the row is played twice.

## Chords-only Mode

```
0:18    D
0:22    F#m
0:26    Bm
0:30    F#m
0:34    G
0:38    D/F#
...
```

Results are printed to stdout or written to `--output-file`; pass `--repo-copy`
to also write a generated copy under `<repo>/outputs/`.
