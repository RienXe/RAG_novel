"""Robust, multi-strategy chapter detection for (mostly Chinese) novel text."""

import re
from typing import Dict, List, Tuple


class RobustChapterDetector:
    """Intelligent chapter detection with multiple fallback strategies."""

    # Common Chinese chapter patterns
    CHAPTER_PATTERNS = [
        (r'第[一二三四五六七八九十百千万0-9]+[章回节]', 0.9),  # 第一章, 第1章
        (r'Chapter\s+(\d+)', 0.8),  # Chapter 1
        (r'CHAPTER\s+(\d+)', 0.8),  # CHAPTER 1
        (r'^\s*(\d+)\.\s+', 0.7),   # 1. Title format
        (r'^\s*Part\s+(\d+)', 0.7),  # Part 1
        (r'^\s*卷\s*[一二三四五六七八九十]', 0.9),  # 卷一, 卷二
        (r'^\s*部\s*[一二三四五六七八九十]', 0.9),  # 第一部, 第二部
    ]

    # Alternative patterns for less common formats
    ALTERNATIVE_PATTERNS = [
        r'^\s*\[.*?\]',  # [Chapter 1]
        r'^\s*\{.*?\}',  # {Chapter 1}
        r'^\s*\d+\s*$',  # Just a number line
        r'^\s*序章',     # Prologue
        r'^\s*尾声',     # Epilogue
        r'^\s*后记',     # Afterword
        r'^\s*前言',     # Preface
    ]

    def __init__(self, min_chapter_length: int = 1000, max_chapter_ratio: float = 0.3):
        """
        Args:
            min_chapter_length: Minimum characters for a valid chapter
            max_chapter_ratio: If one chapter exceeds this ratio of total text, it's likely no chapters found
        """
        self.min_chapter_length = min_chapter_length
        self.max_chapter_ratio = max_chapter_ratio

    def detect_chapters(self, text: str, title: str = "") -> Tuple[List[Dict], str]:
        """
        Detect chapters with multiple strategies and fallbacks.

        Returns:
            Tuple of (chapters, detection_method)
        """
        # Strategy 1: Try standard chapter patterns
        chapters, confidence = self._detect_with_patterns(text)

        if confidence > 0.7 and self._validate_chapters(chapters, text):
            print(f"   ✅ Detected {len(chapters)} chapters with standard patterns")
            return chapters, "standard_patterns"

        # Strategy 2: Try alternative patterns
        chapters, confidence = self._detect_with_alternative_patterns(text)

        if confidence > 0.5 and self._validate_chapters(chapters, text):
            print(f"   ⚠️ Detected {len(chapters)} chapters with alternative patterns")
            return chapters, "alternative_patterns"

        # Strategy 3: Heuristic splitting based on content
        chapters = self._heuristic_split(text)

        if len(chapters) > 1:
            print(f"   📏 Split into {len(chapters)} chapters using heuristics")
            return chapters, "heuristic_split"

        # Final fallback: Treat entire text as one chapter
        print("   📖 No chapters detected - treating entire text as one chapter")
        return [{
            "number": "1",
            "title": title if title else "全文",
            "start_line": 0,
            "end_line": len(text.split('\n')) - 1,
            "content": text
        }], "single_chapter"

    def _detect_with_patterns(self, text: str) -> Tuple[List[Dict], float]:
        """Strategy 1: Use standard chapter patterns."""
        chapters = []
        positions = []
        confidence_sum = 0

        lines = text.split('\n')
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue

            for pattern, confidence in self.CHAPTER_PATTERNS:
                if re.match(pattern, line):
                    positions.append({
                        'line_num': i,
                        'text': line,
                        'confidence': confidence,
                        'pattern': pattern
                    })
                    confidence_sum += confidence
                    break

        if len(positions) < 2:
            return [], 0

        # Build chapters from positions
        for j, pos in enumerate(positions):
            start_line = pos['line_num']
            end_line = positions[j + 1]['line_num'] - 1 if j + 1 < len(positions) else len(lines) - 1

            chapter_content = '\n'.join(lines[start_line:end_line + 1])

            # Extract chapter number
            number = self._extract_chapter_number(pos['text'])

            chapters.append({
                "number": number,
                "title": pos['text'],
                "start_line": start_line,
                "end_line": end_line,
                "content": chapter_content
            })

        avg_confidence = confidence_sum / len(positions) if positions else 0
        return chapters, avg_confidence

    def _detect_with_alternative_patterns(self, text: str) -> Tuple[List[Dict], float]:
        """Strategy 2: Use alternative patterns for non-standard formatting."""
        chapters = []
        positions = []

        lines = text.split('\n')
        for i, line in enumerate(lines):
            line = line.strip()
            if not line or len(line) > 50:  # Chapter titles are usually short
                continue

            for pattern in self.ALTERNATIVE_PATTERNS:
                if re.match(pattern, line):
                    positions.append({
                        'line_num': i,
                        'text': line,
                        'confidence': 0.5,  # Lower confidence for alternative patterns
                        'pattern': pattern
                    })
                    break

        if len(positions) < 2:
            return [], 0

        # Build chapters
        for j, pos in enumerate(positions):
            start_line = pos['line_num']
            end_line = positions[j + 1]['line_num'] - 1 if j + 1 < len(positions) else len(lines) - 1

            chapter_content = '\n'.join(lines[start_line:end_line + 1])

            chapters.append({
                "number": str(j + 1),
                "title": pos['text'],
                "start_line": start_line,
                "end_line": end_line,
                "content": chapter_content
            })

        return chapters, 0.5

    def _heuristic_split(self, text: str) -> List[Dict]:
        """Strategy 3: Split based on content heuristics."""
        lines = text.split('\n')

        # Look for natural break points
        break_points = [0]  # Always start at line 0

        for i, line in enumerate(lines):
            line = line.strip()

            # Check for common section indicators
            if (line and len(line) < 30 and  # Short lines
                (line.endswith('章') or
                 line.endswith('节') or
                 line.endswith('部') or
                 line.isdigit() or
                 re.match(r'^[一二三四五六七八九十]+$', line))):
                if i not in break_points:
                    break_points.append(i)

            # Check for double newlines with content
            elif i > 0 and not line and i - 1 not in break_points and i + 1 < len(lines) and lines[i + 1].strip():
                # Empty line between content - potential break
                prev_content = ''.join(lines[max(0, i - 20):i])
                if len(prev_content) > self.min_chapter_length:
                    break_points.append(i)

        # Sort break points
        break_points.sort()

        if len(break_points) <= 1:
            return [{
                "number": "1",
                "title": "全文",
                "start_line": 0,
                "end_line": len(lines) - 1,
                "content": text
            }]

        # Add final line if needed
        if break_points[-1] < len(lines) - 1:
            break_points.append(len(lines))

        # Create chapters from break points
        chapters = []
        for j in range(len(break_points) - 1):
            start_line = break_points[j]
            end_line = break_points[j + 1] - 1

            # Extract potential title
            title_line = lines[start_line].strip() if lines[start_line].strip() else f"第{j + 1}部分"

            chapters.append({
                "number": str(j + 1),
                "title": title_line,
                "start_line": start_line,
                "end_line": end_line,
                "content": '\n'.join(lines[start_line:end_line + 1])
            })

        return chapters

    def _validate_chapters(self, chapters: List[Dict], full_text: str) -> bool:
        """Validate if detected chapters are reasonable."""
        if len(chapters) <= 1:
            return False

        total_length = len(full_text)

        # Check if any single chapter is too large (> 30% of total)
        for chapter in chapters:
            if len(chapter['content']) > total_length * self.max_chapter_ratio:
                return False

        # Check if chapters are too short
        avg_length = sum(len(c['content']) for c in chapters) / len(chapters)
        if avg_length < self.min_chapter_length:
            return False

        return True

    def _extract_chapter_number(self, title: str) -> str:
        """Extract chapter number from title."""
        patterns = [
            r'第([一二三四五六七八九十百千万0-9]+)[章回节]',
            r'Chapter\s*(\d+)',
            r'CHAPTER\s*(\d+)',
            r'Part\s*(\d+)',
            r'(\d+)\.',
        ]

        for pattern in patterns:
            match = re.search(pattern, title, re.IGNORECASE)
            if match:
                return match.group(1)

        # If no number found, use first few characters
        return title[:10]
