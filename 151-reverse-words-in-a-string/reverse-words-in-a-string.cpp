class Solution {
public:
    string reverseWords(string s) {
        int n = s.size();
        int i = 0;
        vector<string> words;
        while (i < n) {
            // lewati spasi
            while (i < n && s[i] == ' ') i++;
            if (i >= n) break;

            // ambil satu kata
            int start = i;
            while (i < n && s[i] != ' ') i++;
            words.push_back(s.substr(start, i - start));
        }

        reverse(words.begin(), words.end());

        // gabungkan dengan tepat satu spasi
        string result;
        for (int j = 0; j < (int)words.size(); j++) {
            if (j > 0) result += ' ';
            result += words[j];
        }
        return result;

        return s;
    }
};