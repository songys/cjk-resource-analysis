"""
Collect language-ranked model metadata.
"""

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
import time
import json
import datetime
import argparse
import re
import os

# ============================================================
# Configuration
# ============================================================

# Hugging Face API tokens (two tokens; switched automatically on rate limit)
# Set them with the environment variables HF_TOKEN_1 and HF_TOKEN_2
import os
API_TOKENS = [
    os.environ.get("HF_TOKEN_1", ""),  # Token 1
    os.environ.get("HF_TOKEN_2", ""),  # Token 2
]

API_URL = "https://huggingface.co/api/models"

# Language tags for each language group (tags recognized by Hugging Face)
# Several tags are crawled for the same language, then deduplicated
LANGUAGE_TAGS = {
    'ko': ['ko', 'kor'],
    'ja': ['ja', 'jpn', 'jap'],
    'zh': ['zh', 'zho'],
    'en': ['en', 'eng'],
}

# Sort orders (crawl by both downloads and likes for wider coverage)
SORT_ORDERS = ['downloads', 'likes']

# Models per API page
PAGE_SIZE = 100

# Maximum number of pages (default 100, per tag + sort combination)
MAX_PAGES = 100

# Rate-limit settings
RATE_LIMIT_WAIT_BASE = 60  # seconds to wait when both tokens are rate-limited


# ============================================================
# Token rotation with rate-limit handling
# ============================================================

class TokenRotator:
    """Manage two API tokens; switch or wait automatically on rate limit."""

    def __init__(self, tokens):
        self.tokens = [t for t in tokens if t]  # drop empty strings
        self.current_idx = 0
        # Expected time at which each token's rate limit is lifted
        self.blocked_until = [0.0] * len(self.tokens) if self.tokens else [0.0]

    def _get_headers(self, idx):
        if not self.tokens:
            return {}
        return {"Authorization": f"Bearer {self.tokens[idx]}"}

    def get_headers(self):
        """Return headers for a usable token. If both are blocked, sleep first."""
        if not self.tokens:
            return {}

        now = time.time()

        # Return immediately if the current token is usable
        if self.blocked_until[self.current_idx] <= now:
            return self._get_headers(self.current_idx)

        # Try the other token
        other_idx = (self.current_idx + 1) % len(self.tokens)
        if len(self.tokens) > 1 and self.blocked_until[other_idx] <= now:
            self.current_idx = other_idx
            print(f"  [TokenRotator] Switched to token #{self.current_idx + 1}")
            return self._get_headers(self.current_idx)

        # Both blocked: wait until the earliest release time
        earliest = min(self.blocked_until)
        wait = max(earliest - now, 1)
        print(f"  [TokenRotator] All tokens rate-limited. Sleeping {wait:.0f}s ...")
        time.sleep(wait)
        # After waiting, select the released token
        now = time.time()
        for i in range(len(self.tokens)):
            if self.blocked_until[i] <= now:
                self.current_idx = i
                break
        return self._get_headers(self.current_idx)

    def mark_rate_limited(self, retry_after=None):
        """Mark the current token as rate-limited and try switching to the other."""
        wait = retry_after if retry_after else RATE_LIMIT_WAIT_BASE
        self.blocked_until[self.current_idx] = time.time() + wait
        print(f"  [TokenRotator] Token #{self.current_idx + 1} rate-limited for {wait}s")

        if len(self.tokens) > 1:
            other_idx = (self.current_idx + 1) % len(self.tokens)
            if self.blocked_until[other_idx] <= time.time():
                self.current_idx = other_idx
                print(f"  [TokenRotator] Switched to token #{self.current_idx + 1}")


# ============================================================
# Core functions
# ============================================================

def api_request(url, token_rotator, max_retries=3, timeout=15):
    """Rate-limit-aware API request. On 429, switch tokens and retry."""
    for attempt in range(max_retries):
        headers = token_rotator.get_headers()
        try:
            response = requests.get(url, headers=headers, timeout=timeout)

            if response.status_code == 429:
                retry_after = int(response.headers.get('Retry-After', RATE_LIMIT_WAIT_BASE))
                token_rotator.mark_rate_limited(retry_after)
                continue  # the next attempt uses the switched token

            if response.status_code == 404:
                return None

            response.raise_for_status()
            return response

        except requests.exceptions.RequestException:
            if attempt == max_retries - 1:
                return None
            time.sleep(1 * (attempt + 1))

    return None


def parse_link_header(response):
    """Extract the next-cursor URL from the Link header."""
    link_header = response.headers.get('Link', '')
    if not link_header:
        return None
    # Format: <URL>; rel="next"
    for part in link_header.split(','):
        part = part.strip()
        if 'rel="next"' in part:
            url = part.split(';')[0].strip().strip('<>')
            return url
    return None


def list_models_api(lang_tag, sort_order, token_rotator, max_pages=100):
    """Collect model IDs with API cursor pagination."""
    url = f"{API_URL}?language={lang_tag}&sort={sort_order}&limit={PAGE_SIZE}"
    model_ids = []

    for page in range(max_pages):
        resp = api_request(url, token_rotator, max_retries=3)
        if resp is None:
            break

        models = resp.json()
        if not models:
            break

        for m in models:
            mid = m.get('id') or m.get('modelId')
            if mid:
                model_ids.append(mid)

        # Follow cursor pagination via Link header
        next_url = parse_link_header(resp)
        if not next_url:
            break
        url = next_url

        time.sleep(0.3)

    return model_ids


def get_param_count(model_id, api_info, token_rotator):
    # Strategy 1: safetensors metadata from API
    safetensors = api_info.get('safetensors', {})
    if safetensors:
        params = safetensors.get('parameters', {})
        if params:
            if isinstance(params, dict):
                total = sum(params.values())
            else:
                total = params
            return total, 'safetensors'
        total = safetensors.get('total', None)
        if total:
            return total, 'safetensors'

    # Strategy 2: fetch config.json from repo
    try:
        config_url = f"https://huggingface.co/{model_id}/raw/main/config.json"
        resp = api_request(config_url, token_rotator, max_retries=1, timeout=10)
        if resp and resp.status_code == 200:
            config = resp.json()
            if 'num_parameters' in config:
                return config['num_parameters'], 'config_json'
    except Exception:
        pass

    # Strategy 3: check tags for params
    for tag in api_info.get('tags', []):
        if tag.startswith('params:'):
            return tag.split(':')[1], 'tag'

    return None, 'unknown'


def extract_model_tree(soup):
    tree = {
        'tree_adapters': 0,
        'tree_finetunes': 0,
        'tree_quantizations': 0,
        'tree_merges': 0,
    }

    try:
        tree_links = soup.find_all('a', href=re.compile(r'base_model'))
        for link in tree_links:
            text = link.get_text(strip=True).lower()
            count_match = re.search(r'(\d+)', text)
            if not count_match:
                parent_text = link.parent.get_text(strip=True) if link.parent else ''
                count_match = re.search(r'(\d+)', parent_text)

            count = int(count_match.group(1)) if count_match else 0
            href = link.get('href', '')

            if 'adapter' in href.lower() or 'adapter' in text:
                tree['tree_adapters'] = count
            elif 'finetune' in href.lower() or 'finetune' in text:
                tree['tree_finetunes'] = count
            elif 'quantized' in href.lower() or 'quantiz' in text:
                tree['tree_quantizations'] = count
            elif 'merge' in href.lower() or 'merge' in text:
                tree['tree_merges'] = count
    except Exception as e:
        print(f"Error extracting model tree: {e}")

    return tree


# Cache for organization checks
org_cache = {}


def check_is_organization(author, token_rotator):
    if author in org_cache:
        return org_cache[author]

    result = {'is_org': False, 'org_name': None}

    try:
        resp = api_request(
            f"https://huggingface.co/api/organizations/{author}/members",
            token_rotator, max_retries=2, timeout=10
        )
        if resp and resp.status_code == 200:
            result['is_org'] = True
            try:
                org_page = requests.get(
                    f"https://huggingface.co/{author}",
                    timeout=15
                )
                if org_page.status_code == 200:
                    org_soup = BeautifulSoup(org_page.text, 'html.parser')
                    title_tag = org_soup.find('title')
                    if title_tag:
                        title_text = title_tag.get_text(strip=True)
                        org_name = title_text.split(' - ')[0].strip()
                        if org_name:
                            result['org_name'] = org_name
            except Exception:
                result['org_name'] = author
        time.sleep(0.2)
    except Exception:
        pass

    org_cache[author] = result
    return result


def get_model_info(model_id, token_rotator):
    api_url = f"{API_URL}/{model_id}"

    response = api_request(api_url, token_rotator, max_retries=3)
    if response is None:
        return None

    api_info = response.json()

    # Get parameter count
    param_count, param_source = get_param_count(model_id, api_info, token_rotator)
    api_info['param_count'] = param_count
    api_info['param_source'] = param_source

    # HTML scraping for supplementary data (model tree, arxiv)
    web_url = f"https://huggingface.co/{model_id}"
    try:
        response = requests.get(web_url, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')

        arxiv_link = soup.find('a', href=lambda href: href and 'arxiv.org/abs/' in href)
        api_info['arxiv_id'] = arxiv_link['href'].split('/')[-1] if arxiv_link else None

        model_tree = extract_model_tree(soup)
        api_info.update(model_tree)

        if 'cardData' not in api_info or not api_info.get('cardData'):
            try:
                header_div = soup.find('div', {'data-target': 'ModelHeader'})
                if header_div:
                    header_props = json.loads(header_div['data-props'])
                    model_data = header_props.get('model', {})
                    card_data = model_data.get('cardData', {})
                    api_info['cardData'] = card_data
            except Exception:
                pass

    except Exception as e:
        print(f"Error scraping webpage for {model_id}: {e}")
        api_info['arxiv_id'] = None
        api_info.update({'tree_adapters': 0, 'tree_finetunes': 0,
                         'tree_quantizations': 0, 'tree_merges': 0})

    return api_info


def process_model_info(info, token_rotator):
    if not info:
        return None

    def clean_text(text):
        if not isinstance(text, str):
            text = str(text)
        return ' '.join(text.replace('\n', ' ').replace('\t', ' ').replace(';', ' ').split())

    created_at = None
    if '_id' in info:
        try:
            timestamp_hex = info['_id'][:8]
            timestamp = int(timestamp_hex, 16)
            created_at = datetime.datetime.fromtimestamp(timestamp).isoformat()
        except Exception:
            pass

    card_data = info.get('cardData', {}) or {}
    languages = card_data.get('language', [])
    if isinstance(languages, str):
        languages = [languages]

    license_info = card_data.get('license', info.get('license', None))
    if isinstance(license_info, list):
        license_value = license_info[0] if license_info else None
    elif isinstance(license_info, str):
        license_value = license_info
    else:
        license_value = None

    if not license_value:
        for tag in info.get('tags', []):
            if tag.startswith('license:'):
                license_value = tag.split(':', 1)[1]
                break

    author = info.get('author', '')
    org_info = check_is_organization(author, token_rotator)

    return {
        'id': clean_text(info.get('id', 'None')),
        'author': clean_text(info.get('author', 'None')),
        'is_organization': org_info['is_org'],
        'org_name': clean_text(org_info['org_name']) if org_info['org_name'] else 'None',
        'created_at': created_at or 'None',
        'lastModified': clean_text(info.get('lastModified', 'None')),
        'downloads_30': int(info.get('downloads', 0) or 0),
        'likes': int(info.get('likes', 0) or 0),
        'tags': ', '.join(info.get('tags', [])) or 'None',
        'pipeline_tag': clean_text(info.get('pipeline_tag', 'None')),
        'library_name': clean_text(info.get('library_name', 'None')),
        'languages': ', '.join(languages) or 'None',
        'license': clean_text(license_value) if license_value else 'None',
        'param_count': str(info.get('param_count', 'None')) if info.get('param_count') else 'None',
        'param_source': info.get('param_source', 'unknown'),
        'tree_adapters': int(info.get('tree_adapters', 0)),
        'tree_finetunes': int(info.get('tree_finetunes', 0)),
        'tree_quantizations': int(info.get('tree_quantizations', 0)),
        'tree_merges': int(info.get('tree_merges', 0)),
        'private': str(info.get('private', False)),
        'gated': str(info.get('gated', False)),
        'disabled': str(info.get('disabled', False)),
        'arxiv_id': clean_text(info.get('arxiv_id', 'None')) if info.get('arxiv_id') else 'None',
        'description': clean_text(info.get('description', ''))[:200] or 'None',
    }


def main():
    parser = argparse.ArgumentParser(description='Collect HuggingFace model metadata')
    parser.add_argument('--lang', type=str, required=True,
                        choices=list(LANGUAGE_TAGS.keys()),
                        help='Language group (ko, ja, zh, en)')
    parser.add_argument('--max-pages', type=int, default=MAX_PAGES,
                        help=f'Max pages per tag+sort combination (default: {MAX_PAGES})')
    parser.add_argument('--skip-stage1', action='store_true',
                        help='Skip Stage 1 (ID collection), reuse saved ID list')
    args = parser.parse_args()

    lang_tags = LANGUAGE_TAGS[args.lang]
    token_rotator = TokenRotator(API_TOKENS)

    id_list_path = f'model_ids_{args.lang}.json'
    output_path = f'model_meta_{args.lang}.jsonl'

    # Stage 1: Collect model IDs via API
    if args.skip_stage1 and os.path.exists(id_list_path):
        with open(id_list_path, 'r', encoding='utf-8') as f:
            all_model_ids = json.load(f)
        print(f"Stage 1 skipped. Loaded {len(all_model_ids)} model IDs from {id_list_path}")
    else:
        all_model_ids = []
        seen = set()

        for lang_tag in lang_tags:
            for sort_order in SORT_ORDERS:
                print(f"\n=== Listing models: tag={lang_tag}, sort={sort_order} "
                      f"(max {args.max_pages} pages x {PAGE_SIZE}/page) ===")

                model_ids = list_models_api(
                    lang_tag, sort_order, token_rotator, max_pages=args.max_pages
                )

                combo_count = 0
                for mid in model_ids:
                    if mid not in seen:
                        seen.add(mid)
                        all_model_ids.append(mid)
                        combo_count += 1

                print(f"  [{lang_tag}/{sort_order}]: {len(model_ids)} fetched, "
                      f"{combo_count} new unique")

        # Save ID list for resume
        with open(id_list_path, 'w', encoding='utf-8') as f:
            json.dump(all_model_ids, f, ensure_ascii=False)
        print(f"\nSaved {len(all_model_ids)} model IDs to {id_list_path}")

    print(f"Total unique models (seed): {len(all_model_ids)}")

    # Stage 2: Fetch details with incremental saving.
    # Resume existing records without rewriting or migrating their metadata.
    done_ids = set()
    if os.path.exists(output_path):
        with open(output_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        record = json.loads(line)
                        done_ids.add(record.get('id', ''))
                    except json.JSONDecodeError:
                        continue
        print(f"Resuming: {len(done_ids)} models already collected, skipping.")

    remaining = [mid for mid in all_model_ids if mid not in done_ids]
    print(f"Models to fetch: {len(remaining)}")

    collected = len(done_ids)
    with open(output_path, 'a', encoding='utf-8') as f:
        for model_id in tqdm(remaining, desc="Fetching model details"):
            try:
                info = get_model_info(model_id, token_rotator)
                processed = process_model_info(info, token_rotator)
                if processed:
                    f.write(json.dumps(processed, ensure_ascii=False) + '\n')
                    f.flush()
                    collected += 1
                else:
                    # API failure (gated, approval required, etc.): save an error record
                    error_record = {
                        'id': model_id,
                        '_error': True,
                        '_error_reason': 'api_failed_or_gated',
                    }
                    f.write(json.dumps(error_record, ensure_ascii=False) + '\n')
                    f.flush()
                    print(f"  [SKIP] {model_id}: saved error record (gated/approve?)")
            except Exception as e:
                # Save an error record on exceptions too, so a rerun skips this model
                error_record = {
                    'id': model_id,
                    '_error': True,
                    '_error_reason': str(e)[:200],
                }
                try:
                    f.write(json.dumps(error_record, ensure_ascii=False) + '\n')
                    f.flush()
                except Exception:
                    pass
                print(f"  [ERROR] {model_id}: {e}")
            time.sleep(0.5)

    # Stage 3: Summary
    print(f"\nResults saved to: {output_path}")

    records = []
    error_count = 0
    with open(output_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                    if r.get('_error'):
                        error_count += 1
                    else:
                        records.append(r)
                except json.JSONDecodeError:
                    continue

    print(f"Total models collected: {len(records)}")
    print(f"Error/skipped records: {error_count}")

    if records:
        records.sort(key=lambda x: x.get('downloads_30', 0), reverse=True)
        print("\nTop 10 models by downloads:")
        for r in records[:10]:
            print(f"  {r['id']:50s}  dl={r['downloads_30']}  "
                  f"likes={r['likes']}  params={r['param_count']}  "
                  f"org={r['is_organization']}")

        org_count = sum(1 for r in records if r.get('is_organization'))
        print(f"\nModels from organizations: {org_count}/{len(records)}")


if __name__ == "__main__":
    main()
