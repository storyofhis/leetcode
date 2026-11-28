func lengthOfLongestSubstring(s string) int {
    left, maxLength := 0, 0
    charSet := make(map[byte]bool)
    for right := 0; right < len(s); right++ {
        for charSet[s[right]] { // selama charSet bernilai true
            delete(charSet, s[left])
            left++
        }
        charSet[s[right]] = true
        maxLength = max(maxLength, right - left + 1);
    }
    return maxLength;
}