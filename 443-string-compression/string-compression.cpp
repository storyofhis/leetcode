class Solution {
    // ["a","a","b","b","c","c","c"]
public:
    int compress(vector<char>& chars) {
        int n = chars.size();
        int read = 0;
        int write = 0;

        while (read < n) {
            cout << read << " ";
            char cur = chars[read]; // [0]=a, [2]=b, [4]=c
            int count = 0; // 0, 

            while (read < n && cur == chars[read]) { // a=[0] a=[1] a!=[2] b=[2] b=[3] b!=[4] c=[4] c=[5] c=[6]
                read++; // 1, 2, 3, 4, 5, 6, 7
                count++; // 1, 2, 3
            }

            chars[write++] = cur; // chars[1]=a, chars[3]=b, chars[5]=c

            if (count > 1) { // 2, 2, 3
                string digits = to_string(count); // "2", "2", "3"
                for (char d : digits) {
                    chars[write++] = d; //chars[2] = '2', chars[4] = '2', chars[6]='3'
                }
            }
        }

        return write;
    }
};