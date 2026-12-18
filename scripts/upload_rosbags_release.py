#!/usr/bin/env python3
"""
Upload all compressed ROS 2 bags (*.tar.gz) to a GitHub Release on
trieutuan-11/turtlebot4_real_guiding (resumable, skips already-uploaded assets).

Usage:
  python3 upload_rosbags_release.py
  # or:
  GITHUB_TOKEN=ghp_xxx python3 upload_rosbags_release.py
"""

import argparse
import getpass
import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request


DEFAULT_REPO = 'trieutuan-11/turtlebot4_real_guiding'
DEFAULT_TAG = 'rosbags-20261218'
DEFAULT_TITLE = 'TurtleBot 4 Real Guiding Experiment Rosbags (2026-12-16 to 2026-12-18)'
DEFAULT_DIR = '/home/soohee/Turtlebot4/robot_navigation/bags_release'


def api_request(url: str, token: str, method: str = 'GET', payload=None):
    headers = {
        'Authorization': f'Bearer {token}',
        'Accept': 'application/vnd.github+json',
        'X-GitHub-Api-Version': '2022-11-28',
        'User-Agent': 'turtlebot4-rosbag-uploader',
    }
    data = None
    if payload is not None:
        data = json.dumps(payload).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode('utf-8'))


def get_or_create_release(repo: str, tag: str, title: str, body: str, token: str):
    url_get = f'https://api.github.com/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}'
    try:
        rel = api_request(url_get, token, method='GET')
        print(f'[INFO] Found existing release: {rel.get("html_url")}')
        return rel
    except urllib.error.HTTPError as e:
        if e.code != 404:
            detail = e.read().decode('utf-8', errors='replace')
            raise RuntimeError(f'GitHub API error {e.code}: {detail}') from e

    url_create = f'https://api.github.com/repos/{repo}/releases'
    payload = {
        'tag_name': tag,
        'target_commitish': 'main',
        'name': title,
        'body': body,
        'draft': False,
        'prerelease': False,
    }
    try:
        rel = api_request(url_create, token, method='POST', payload=payload)
        print(f'[INFO] Created release: {rel.get("html_url")}')
        return rel
    except urllib.error.HTTPError as e:
        detail = e.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'Failed to create release ({e.code}): {detail}') from e


def upload_asset(upload_url_tmpl: str, filepath: str, token: str):
    fname = os.path.basename(filepath)
    base_url = upload_url_tmpl.split('{', 1)[0]
    url = f'{base_url}?name={urllib.parse.quote(fname)}'
    size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f'\n[UPLOAD] {fname} ({size_mb:.1f} MB) ...', flush=True)

    cmd = [
        'curl', '--fail', '--progress-bar',
        '-X', 'POST',
        '-H', f'Authorization: Bearer {token}',
        '-H', 'Accept: application/vnd.github+json',
        '-H', 'X-GitHub-Api-Version: 2022-11-28',
        '-H', 'Content-Type: application/gzip',
        '--data-binary', f'@{filepath}',
        url,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f'curl upload failed for {fname} (exit {res.returncode}): {res.stdout[:300]}')
    try:
        info = json.loads(res.stdout)
        print(f'  -> OK: {info.get("browser_download_url", fname)}')
    except Exception:
        print(f'  -> OK: {fname}')


def main():
    parser = argparse.ArgumentParser(description='Upload compressed rosbags to GitHub Releases.')
    parser.add_argument('--repo', default=DEFAULT_REPO)
    parser.add_argument('--tag', default=DEFAULT_TAG)
    parser.add_argument('--title', default=DEFAULT_TITLE)
    parser.add_argument('--dir', default=DEFAULT_DIR)
    args = parser.parse_args()

    if not os.path.isdir(args.dir):
        print(f'[ERROR] Directory not found: {args.dir}', file=sys.stderr)
        sys.exit(1)

    files = sorted(
        os.path.join(args.dir, f)
        for f in os.listdir(args.dir)
        if f.endswith('.tar.gz')
    )
    if not files:
        print(f'[ERROR] No .tar.gz files found in {args.dir}', file=sys.stderr)
        sys.exit(1)

    token = os.environ.get('GITHUB_TOKEN') or os.environ.get('GH_TOKEN') or ''
    if not token:
        token = getpass.getpass('Enter GitHub Personal Access Token (needs repo/contents write): ').strip()
    if not token:
        print('[ERROR] No GitHub token provided.', file=sys.stderr)
        sys.exit(1)

    total_mb = sum(os.path.getsize(f) for f in files) / (1024 * 1024)
    lines = [
        f'Recorded ROS 2 experiment bags from TurtleBot 4 real-robot adaptive human-guiding trials ({len(files)} bags, {total_mb:.0f} MB compressed from ~2.7 GB).',
        '',
        '### Extract & Replay',
        '```bash',
        'tar -xzf <bag_name>.tar.gz',
        'ros2 bag info <bag_name>',
        'ros2 bag play <bag_name>',
        '```',
    ]
    body = '\n'.join(lines)

    rel = get_or_create_release(args.repo, args.tag, args.title, body, token)
    existing = {a['name']: a['size'] for a in rel.get('assets', [])}
    upload_tmpl = rel['upload_url']

    uploaded = 0
    skipped = 0
    for fp in files:
        fname = os.path.basename(fp)
        fsize = os.path.getsize(fp)
        if fname in existing and existing[fname] == fsize:
            print(f'[SKIP] Already uploaded: {fname} ({fsize / (1024*1024):.1f} MB)')
            skipped += 1
            continue
        upload_asset(upload_tmpl, fp, token)
        uploaded += 1

    print(f'\n[DONE] Uploaded: {uploaded}, Skipped: {skipped}')
    print(f'Release URL: {rel.get("html_url")}')


if __name__ == '__main__':
    main()
