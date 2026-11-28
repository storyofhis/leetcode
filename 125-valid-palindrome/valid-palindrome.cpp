class Solution {
public:
    bool isPalindrome(string s) {
        string t = "";
        for (char ch : s) {
            if (isalnum(ch)) {
                t.push_back(tolower(ch));
            }
        }

        s = t;

        reverse(t.begin(), t.end());
        return s == t;
    }
};