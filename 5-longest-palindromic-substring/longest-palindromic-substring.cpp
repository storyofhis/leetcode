class Solution {
private: 
    string palindrome(string str, int i, int j) {
        int n = str.size();
        int left = i;
        int right = j;

        while (left >= 0 && right < n && str[left] == str[right]) {
            left--;
            right++;
        }

        return str.substr(left + 1, right - left - 1);
    }

public: // input : s = babad -> n = 5 
    string longestPalindrome(string s) {
        string ans = "";

        for (int i = 0; i < s.size(); i++) {
            string odd = palindrome(s, i, i);
            if (odd.size() > ans.size()) {
                ans = odd;
            }

            string even = palindrome(s, i , i + 1);
            if (even.size() > ans.size()) {
                ans = even;
            }
        }

        return ans;
    }
};