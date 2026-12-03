class Solution {
    func isPalindrome(_ s: String) -> Bool {
        // 1. Filter alphanumeric characters, lowercase, and convert to an Array for Int indexing
        let chars = Array(s.lowercased().filter { $0.isLetter || $0.isNumber })
        
        var left = 0
        var right = chars.count - 1
        
        while left < right {
            if chars[left] != chars[right] {
                return false
            }
            left += 1
            right -= 1
        }
        
        // 2. Return true when all pairs match
        return true
    }
}
