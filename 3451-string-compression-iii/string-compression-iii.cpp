class Solution {
// abcde
public:
    string compressedString(string word) {
        int n = word.size();
        int read = 0;
        string ans;
        
        while (read < n) {
            int cur = word[read];
            int count = 0;
            
            while(read < n && cur == word[read] && count < 9) {
                read++;
                count++;
            }

            ans.push_back('0' + count);
            ans.push_back(cur);
        }

        return ans;
    }
};