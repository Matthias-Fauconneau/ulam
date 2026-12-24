#!/usr/bin/env fish

set -l repo_root (realpath (dirname (status filename))/..)
set -l src_dir "$repo_root/examples"
set -l assets_repo "$repo_root/gh-assets"
set -l dest_dir "$assets_repo/ulam"
set -l readme "$repo_root/README.md"

if not test -d "$assets_repo/.git"
    echo "Error: $assets_repo is not a git repository." >&2
    exit 1
end

argparse 'm/message=' -- $argv
or exit 1

set -l files $argv
if test (count $files) -eq 0
    # Default to only the images referenced in README.md's gallery
    set files (grep -oE 'gh-assets/master/ulam/[^"]+\.(png|webp)' "$readme" | sed 's|gh-assets/master/ulam/||' | sort -u)
end

mkdir -p "$dest_dir"

for name in $files
    set -l base (basename "$name")
    if test -f "$src_dir/$base"
        cp -u "$src_dir/$base" "$dest_dir/$base"
    else
        echo "Warning: $src_dir/$base not found, skipping." >&2
    end
end

set -l status_lines (git -C "$assets_repo" status --porcelain ulam/)
if test (count $status_lines) -eq 0
    echo "No changes in gh-assets/ulam."
    exit 0
end

set -l msg ""
if set -q _flag_message
    set msg $_flag_message
else
    set -l added
    set -l updated
    set -l removed

    for line in $status_lines
        set -l code (string sub -l 2 -- "$line")
        set -l path (string sub -s 4 -- "$line")
        set -l stem (string replace -r '\.(png|webp)$' '' -- (basename "$path"))
        switch $code
            case '??' 'A*' '*A'
                set -a added $stem
            case 'D*' '*D'
                set -a removed $stem
            case '*'
                set -a updated $stem
        end
    end

    set -l parts
    if test (count $added) -gt 0
        set -a parts "add "(string join ', ' -- $added)
    end
    if test (count $updated) -gt 0
        set -a parts "update "(string join ', ' -- $updated)
    end
    if test (count $removed) -gt 0
        set -a parts "remove "(string join ', ' -- $removed)
    end

    set -l summary (string join '; ' -- $parts)
    if test (count $status_lines) -gt 4
        set msg "feat(ulam): update "(count $status_lines)" image assets"
    else
        set msg "feat(ulam): $summary"
    end
end

echo "Commit message: $msg"
git -C "$assets_repo" add ulam/
and git -C "$assets_repo" status --short ulam/
and git -C "$assets_repo" commit -m "$msg"
and git -C "$assets_repo" push
