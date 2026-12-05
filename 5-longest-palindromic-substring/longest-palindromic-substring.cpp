class Solution {
private: 
    string palindrome(string str, int i, int j) {
        int n = str.size();
        int left = i; 
        int right = j; 

        while (left >= 0 && right < n && str[left] == str[right]) { 
            left--; // -1, 0 -> -1,  
            right++; // 1, 2 -> 3,
        }

        return str.substr(left + 1, right - left - 1); 
        // (0, 1-(-1)-1) -> (0,1) b
        // (1, 1-(0)-1) -> (1,0) ""
        // (0, 3-(-1)-1) -> (0,3) bab
        // (1, 2-(1)-1) -> (1,1) ""
    
    }

public: // input : s = bab -> n = 5 
    string longestPalindrome(string s) {
        string ans = "";

        for (int i = 0; i < s.size(); i++) { 
            string odd = palindrome(s, i, i); // (0,0), (1,1)
            if (odd.size() > ans.size()) {
                ans = odd; // b, bab
            }

            string even = palindrome(s, i , i + 1); // (0,1), (1,2) 
            if (even.size() > ans.size()) { // kalau kosong ("") gk mungkin ada store ke ans
                ans = even; // "", ""
                cout << ans << " ";
            }
        }

        return ans;
    }
};
