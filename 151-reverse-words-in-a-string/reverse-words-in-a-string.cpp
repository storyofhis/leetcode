class Solution {
    // index:  0 1 2 3 4 5 6 7 8 9 10 11 12 13 14
    // char:   t h e _ s k y _ i s _  b  l  u  e
public:
    string reverseWords(string s) {
        int n = s.size();
        int i = 0;
        
        vector<string> res;
        while (i < n) {
            while (i < n && s[i] == ' ') i++;
            if (i >= n) break;

            int start = i;
            while (i < n && s[i] != ' ') i++;

            res.push_back(s.substr(start, i -  start));
        }
        
        reverse(res.begin(), res.end());

        string ans;
        for (int j = 0; j < (int)res.size(); j++) {
            if (j > 0) ans += ' '; // j > 0 -> j index ke space nya itu sendiri
            ans += res[j];
        }
        return ans;
    }
};