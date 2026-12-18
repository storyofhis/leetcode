class Solution {
    // index:  0 1 2 3 4 5 6 7 8 9 10 11 12 13 14
    // char:   t h e _ s k y _ i s _  b  l  u  e
public:
    string reverseWords(string s) {
        int n = s.size(); // 15
        int i = 0;
        vector<string> words;

        while (i < n) { // i = 0, 3, 7, 10, 15 (berhenti)
            // lewati spasi
            while (i < n && s[i] == ' ') i++; // 3→4, 7→8, 10→11
            if (i >= n) break;

            // ambil satu kata
            int start = i; // 0, 4, 8, 11
            while (i < n && s[i] != ' ') i++; // berhenti di 3, 7, 10, 15
            // substr(start, panjang): panjang = i - start
            words.push_back(s.substr(start, i - start));
            // (0,3)="the", (4,3)="sky", (8,2)="is", (11,4)="blue"
        }

        reverse(words.begin(), words.end()); // [blue, is, sky, the]

        // gabungkan dengan tepat satu spasi
        string result;
        for (int j = 0; j < words.size(); j++) {
            if (j > 0) result += ' ';
            result += words[j];
        }
        return result; // "blue is sky the"
    }
};